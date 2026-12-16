import os
import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import open_clip
from sklearn.metrics import roc_auc_score
from run_poc import binary_entropy, compute_aurc, MODEL_ID, DEVICE
from run_derm import load_pad_ufes, load_derm_prompts, multiclass_entropy

K = 16
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def get_derm_tta_transform(mode):
    if mode == "standard":
        return T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(20),
            T.RandomResizedCrop(224, scale=(0.8, 1.0)),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    elif mode == "safe":
        # preserve pigmentation/color cues (critical in dermoscopy/melanoma)
        return T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.CenterCrop(224),
            T.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    raise ValueError(mode)


@torch.no_grad()
def get_derm_tta_embeddings(model, paths, mode, cache_path, k=K, img_batch=4):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_derm_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(42)

    all_feats = []
    for i in tqdm(range(0, len(paths), img_batch), desc=os.path.basename(cache_path)):
        chunk = paths[i:i + img_batch]
        views = []
        for p in chunk:
            img = base_resize(Image.open(p).convert("RGB"))
            for _ in range(k):
                views.append(tf(img))
        x = torch.stack(views).to(DEVICE)
        f = model.encode_image(x)
        f = (f / f.norm(dim=-1, keepdim=True)).cpu().view(len(chunk), k, -1)
        all_feats.append(f)

    feats = torch.cat(all_feats, dim=0)
    torch.save(feats, cache_path)
    return feats


@torch.no_grad()
def main():
    paths, y_bin, y_mc = load_pad_ufes()
    _, mc_groups = load_derm_prompts()

    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    with open("prompts_derm.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    canon = cfg["canonical"]
    c_neg = model.encode_text(tok([canon["neg"]]).to(DEVICE))
    c_pos = model.encode_text(tok([canon["pos"]]).to(DEVICE))
    c_neg = (c_neg / c_neg.norm(dim=-1, keepdim=True)).cpu()[0]
    c_pos = (c_pos / c_pos.norm(dim=-1, keepdim=True)).cpu()[0]

    # canonical 5-class prompt (first syntactic prompt)
    mc_canon_txt = mc_groups["syntactic"][0]
    mc_txt = model.encode_text(tok(mc_canon_txt).to(DEVICE))
    mc_txt = (mc_txt / mc_txt.norm(dim=-1, keepdim=True)).cpu()  # (5, D)

    mask = y_mc >= 0

    for mode in ["standard", "safe"]:
        tta_emb = get_derm_tta_embeddings(model, paths, mode, f"cache/biomedclip_tta_{mode}_padufes.pt")

        # Binary
        s_neg = torch.einsum("nkd,d->nk", tta_emb, c_neg)
        s_pos = torch.einsum("nkd,d->nk", tta_emb, c_pos)
        p1 = torch.softmax(torch.stack([s_neg, s_pos], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != y_bin).astype(np.int64)
        var = p1.var(1)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        msp = 1.0 - np.maximum(mp, 1.0 - mp)
        print(f"\n[PAD-UFES Binary | {mode.upper()} TTA] Acc: {(pred == y_bin).mean():.4f} | ZS_AUC: {roc_auc_score(y_bin, mp):.4f} | MSP: {roc_auc_score(err, msp):.4f} | Var: {roc_auc_score(err, var):.4f} | JSD: {roc_auc_score(err, jsd):.4f} | AURC(JSD): {compute_aurc(err, jsd):.4f}")

        # 5-Class Multiclass
        emb_m = tta_emb[mask]
        ym = y_mc[mask]
        logits = torch.einsum("nkd,cd->nkc", emb_m, mc_txt) * ls
        probs = torch.softmax(logits, dim=-1).numpy()
        mean_p = probs.mean(axis=1)
        pred_m = mean_p.argmax(axis=1)
        err_m = (pred_m != ym).astype(np.int64)
        msp_m = 1.0 - mean_p.max(axis=1)
        var_m = probs.var(axis=1).mean(axis=1)
        jsd_m = multiclass_entropy(mean_p) - multiclass_entropy(probs).mean(axis=1)
        flip_m = (probs.argmax(axis=2) != pred_m[:, None]).mean(axis=1)
        print(f"[PAD-UFES 5-Class | {mode.upper()} TTA] Acc: {(pred_m == ym).mean():.4f} | MSP: {roc_auc_score(err_m, msp_m):.4f} | Var: {roc_auc_score(err_m, var_m):.4f} | JSD: {roc_auc_score(err_m, jsd_m):.4f} | Flip: {roc_auc_score(err_m, flip_m):.4f} | AURC(JSD): {compute_aurc(err_m, jsd_m):.4f}")


if __name__ == "__main__":
    main()
