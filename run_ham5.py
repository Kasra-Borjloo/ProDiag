import os
import io
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import open_clip
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import roc_auc_score
from run_poc import compute_aurc, MODEL_ID, DEVICE
from run_derm import load_derm_prompts, multiclass_entropy
from run_derm_tta import get_derm_tta_transform, K


def to_pil(x):
    if isinstance(x, dict):
        return Image.open(io.BytesIO(x["bytes"])).convert("RGB")
    return x.convert("RGB")


@torch.no_grad()
def extract_openclip_ham5(model, preprocess, ds, cache_path, batch_size=64):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    feats = []
    n = len(ds)
    for i in tqdm(range(0, n, batch_size), desc=os.path.basename(cache_path)):
        batch = [preprocess(to_pil(ds[j]["image"])) for j in range(i, min(i + batch_size, n))]
        x = torch.stack(batch).to(DEVICE)
        f = model.encode_image(x)
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def extract_hf_ham5(model, proc, ds, cache_path, batch_size=64):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    feats = []
    n = len(ds)
    for i in tqdm(range(0, n, batch_size), desc=os.path.basename(cache_path)):
        imgs = [to_pil(ds[j]["image"]) for j in range(i, min(i + batch_size, n))]
        inp = proc(images=imgs, return_tensors="pt").to(DEVICE)
        f = model.get_image_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out

DX_TO_5 = {
    "melanoma": 0,
    "melanocytic_Nevi": 1,
    "basal_cell_carcinoma": 2,
    "actinic_keratoses": 3,
    "benign_keratosis-like_lesions": 4,
}


def load_ham5():
    ds = load_dataset("parquet", data_files="data/derm/ham10000_7class/test.parquet", split="train")
    keep = [i for i, d in enumerate(ds["dx"]) if d in DX_TO_5]
    sub = ds.select(keep)
    y = np.array([DX_TO_5[d] for d in sub["dx"]], dtype=np.int64)
    return sub, y


def eval_mc(emb, y, enc_mc, ls, title):
    print(f"\n--- {title} (N={len(y)}) ---")
    print(f"{'Group':<12} {'Acc':>6} | {'MSP':>6} {'Ent':>6} {'Var':>6} {'JSD':>6} {'Flip':>6} | {'AURC_MSP':>8} {'AURC_JSD':>8}")
    for gname, txt in enc_mc.items():
        logits = torch.einsum("nd,mcd->nmc", emb, txt) * ls
        probs = torch.softmax(logits, dim=-1).numpy()
        mp = probs.mean(1)
        pred = mp.argmax(1)
        err = (pred != y).astype(np.int64)
        msp = 1.0 - mp.max(1)
        ent = multiclass_entropy(mp)
        var = probs.var(1).mean(1)
        jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
        flip = (probs.argmax(2) != pred[:, None]).mean(1)
        print(f"{gname:<12} {(pred == y).mean():>6.3f} | {roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, ent):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} {roc_auc_score(err, flip):>6.4f} | {compute_aurc(err, msp):>8.4f} {compute_aurc(err, jsd):>8.4f}")


@torch.no_grad()
def get_ham5_tta(model, ds, mode, cache_path, k=K, img_batch=4):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_derm_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(42)
    feats = []
    n = len(ds)
    for i in tqdm(range(0, n, img_batch), desc=os.path.basename(cache_path)):
        views = []
        cnt = min(img_batch, n - i)
        for j in range(i, i + cnt):
            img = base_resize(to_pil(ds[j]["image"]))
            for _ in range(k):
                views.append(tf(img))
        x = torch.stack(views).to(DEVICE)
        f = model.encode_image(x)
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().view(cnt, k, -1))
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def main():
    ds, y = load_ham5()
    _, mc_groups = load_derm_prompts()

    # 1. BiomedCLIP + TTA
    print("================ BIOMEDCLIP (HAM10000 5-CLASS) ================")
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    enc_mc = {}
    for k, plist in mc_groups.items():
        f = model.encode_text(tok([t for row in plist for t in row]).to(DEVICE))
        enc_mc[k] = (f / f.norm(dim=-1, keepdim=True)).cpu().view(len(plist), 5, -1)

    emb = extract_openclip_ham5(model, preprocess, ds, "cache/biomedclip_ham5.pt")
    eval_mc(emb, y, enc_mc, ls, "BiomedCLIP on HAM10000 5-Class")

    mc_c_txt = enc_mc["syntactic"][0]
    for mode in ["standard", "safe"]:
        tta = get_ham5_tta(model, ds, mode, f"cache/biomedclip_tta_{mode}_ham5.pt")
        probs = torch.softmax(torch.einsum("nkd,cd->nkc", tta, mc_c_txt) * ls, dim=-1).numpy()
        mp = probs.mean(1)
        pred = mp.argmax(1)
        err = (pred != y).astype(np.int64)
        msp = 1.0 - mp.max(1)
        var = probs.var(1).mean(1)
        jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
        flip = (probs.argmax(2) != pred[:, None]).mean(1)
        print(f"[HAM5 | {mode.upper()} TTA] Acc: {(pred == y).mean():.4f} | MSP: {roc_auc_score(err, msp):.4f} | Var: {roc_auc_score(err, var):.4f} | JSD: {roc_auc_score(err, jsd):.4f} | Flip: {roc_auc_score(err, flip):.4f} | AURC(JSD): {compute_aurc(err, jsd):.4f}")

    del model
    torch.cuda.empty_cache()

    # 2. OpenAI CLIP
    print("\n================ OPENAI CLIP (HAM10000 5-CLASS) ================")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()
    enc_mc = {}
    for k, plist in mc_groups.items():
        f = model.encode_text(tok([t for row in plist for t in row]).to(DEVICE))
        enc_mc[k] = (f / f.norm(dim=-1, keepdim=True)).cpu().view(len(plist), 5, -1)
    emb = extract_openclip_ham5(model, preprocess, ds, "cache/openaiclip_ham5.pt")
    eval_mc(emb, y, enc_mc, ls, "OpenAI CLIP on HAM10000 5-Class")
    del model
    torch.cuda.empty_cache()

    # 3. PubMedCLIP
    print("\n================ PUBMEDCLIP (HAM10000 5-CLASS) ================")
    hf_id = "flaviagiammarino/pubmed-clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(hf_id)
    ls = model.logit_scale.exp().item()
    enc_mc = {}
    for k, plist in mc_groups.items():
        inp = proc(text=[t for row in plist for t in row], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        f = model.get_text_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        enc_mc[k] = (f / f.norm(dim=-1, keepdim=True)).cpu().view(len(plist), 5, -1)
    emb = extract_hf_ham5(model, proc, ds, "cache/pubmedclip_ham5.pt")
    eval_mc(emb, y, enc_mc, ls, "PubMedCLIP on HAM10000 5-Class")


if __name__ == "__main__":
    main()
