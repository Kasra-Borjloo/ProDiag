import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import open_clip
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, DEVICE, to_pil,
    load_ham5, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc, compute_fpr95,
)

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
        return T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.CenterCrop(224),
            T.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    raise ValueError(mode)


@torch.no_grad()
def get_derm_tta(model, items, is_hf, mode, cache_path, k=K, img_batch=4):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_derm_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(42)
    feats = []
    n = len(items)
    for i in tqdm(range(0, n, img_batch), desc=os.path.basename(cache_path)):
        views = []
        cnt = min(img_batch, n - i)
        for j in range(i, i + cnt):
            img = base_resize(to_pil(items[j]["image"]) if is_hf else Image.open(items[j]).convert("RGB"))
            for _ in range(k):
                views.append(tf(img))
        f = model.encode_image(torch.stack(views).to(DEVICE))
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().view(cnt, k, -1))
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


def eval_mc5_tta(tta_emb, y, mc_txt, ls, label):
    probs = torch.softmax(torch.einsum("nkd,cd->nkc", tta_emb, mc_txt) * ls, dim=-1).numpy()
    mp = probs.mean(1)
    pred = mp.argmax(1)
    err = (pred != y).astype(np.int64)
    jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
    var = probs.var(1).mean(1)
    flip = (probs.argmax(2) != pred[:, None]).mean(1)
    print(f"{label:<28} | Acc={1-err.mean():.3f} | Var={roc_auc_score(err, var):.4f} JSD={roc_auc_score(err, jsd):.4f} Flip={roc_auc_score(err, flip):.4f} | AURC={compute_aurc(err, jsd):.4f} E-AURC={compute_eaurc(err, jsd):.4f} FPR95={compute_fpr95(err, jsd):.4f}")


@torch.no_grad()
def main():
    model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    canon, _, mc_groups = load_derm_prompts()
    f_mc = model.encode_text(tok(mc_groups["syntactic"][0]).to(DEVICE))
    mc_txt = (f_mc / f_mc.norm(dim=-1, keepdim=True)).cpu()
    cn = model.encode_text(tok([canon["neg"]]).to(DEVICE))
    cp = model.encode_text(tok([canon["pos"]]).to(DEVICE))
    cn, cp = (cn / cn.norm(dim=-1, keepdim=True)).cpu()[0], (cp / cp.norm(dim=-1, keepdim=True)).cpu()[0]

    ham5_ds, ham5_y = load_ham5()
    pad_paths, pad_yb, pad_ym, _ = load_pad_ufes()
    mask = pad_ym >= 0

    for mode in ["standard", "safe"]:
        ham_tta = get_derm_tta(model, ham5_ds, True, mode, f"cache/biomedclip_tta_{mode}_ham5.pt")
        eval_mc5_tta(ham_tta, ham5_y, mc_txt, ls, f"HAM10000 5-Class {mode.upper()} TTA")

        pad_tta = get_derm_tta(model, pad_paths, False, mode, f"cache/biomedclip_tta_{mode}_padufes.pt")
        eval_mc5_tta(pad_tta[mask], pad_ym[mask], mc_txt, ls, f"PAD-UFES 5-Class {mode.upper()} TTA")

        p1 = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", pad_tta, cn), torch.einsum("nkd,d->nk", pad_tta, cp)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        err = ((mp >= 0.5).astype(np.int64) != pad_yb).astype(np.int64)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        print(f"{'PAD-UFES Binary ' + mode.upper() + ' TTA':<28} | Acc={1-err.mean():.3f} | Var={roc_auc_score(err, p1.var(1)):.4f} JSD={roc_auc_score(err, jsd):.4f} | AURC={compute_aurc(err, jsd):.4f}")


if __name__ == "__main__":
    main()
