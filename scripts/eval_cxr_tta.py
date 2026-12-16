import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import open_clip
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, PUBMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, binary_entropy,
    compute_aurc, compute_eaurc, compute_fpr95,
)

K = 16
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def get_cxr_tta_transform(mode):
    if mode == "standard":
        return T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(10),
            T.RandomResizedCrop(224, scale=(0.85, 1.0)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    elif mode == "safe":
        return T.Compose([
            T.CenterCrop(224),
            T.RandomAffine(degrees=5, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    raise ValueError(mode)


@torch.no_grad()
def get_tta_embeddings(encode_fn, paths, mode, seed, cache_path, k=K, img_batch=4):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_cxr_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(seed)
    feats = []
    for i in tqdm(range(0, len(paths), img_batch), desc=os.path.basename(cache_path)):
        chunk = paths[i:i + img_batch]
        views = []
        for p in chunk:
            img = base_resize(Image.open(p).convert("RGB"))
            for _ in range(k):
                views.append(tf(img))
        f = encode_fn(torch.stack(views).to(DEVICE))
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().view(len(chunk), k, -1))
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def benchmark_latency(model, preprocess, sample_path, p_neg, p_pos, ls, n_warmup=10, n_runs=50):
    img = T.Resize(256)(Image.open(sample_path).convert("RGB"))
    pn_g, pp_g = p_neg.to(DEVICE), p_pos.to(DEVICE)
    cn_g, cp_g = pn_g[:1], pp_g[:1]

    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        f = model.encode_image(preprocess(img).unsqueeze(0).to(DEVICE))
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ pn_g.T, f @ pp_g.T], dim=-1) * ls, dim=-1)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_runs):
        f = model.encode_image(preprocess(img).unsqueeze(0).to(DEVICE))
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ pn_g.T, f @ pp_g.T], dim=-1) * ls, dim=-1)
    torch.cuda.synchronize()
    pd_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    pd_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

    tf = get_cxr_tta_transform("standard")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        f = model.encode_image(torch.stack([tf(img) for _ in range(K)]).to(DEVICE))
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ cn_g.T, f @ cp_g.T], dim=-1) * ls, dim=-1)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_runs):
        f = model.encode_image(torch.stack([tf(img) for _ in range(K)]).to(DEVICE))
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ cn_g.T, f @ cp_g.T], dim=-1) * ls, dim=-1)
    torch.cuda.synchronize()
    tta_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    tta_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

    print(f"Latency (batch=1): Prompt Disagreement={pd_ms:.2f} ms ({pd_mem:.1f} MB) | {K}x TTA={tta_ms:.2f} ms ({tta_mem:.1f} MB) | Speedup={tta_ms / pd_ms:.2f}x")


def score_tta(tta_emb, y, c_neg, c_pos, ls):
    p1 = torch.softmax(
        torch.stack([torch.einsum("nkd,d->nk", tta_emb, c_neg), torch.einsum("nkd,d->nk", tta_emb, c_pos)], dim=-1) * ls,
        dim=-1,
    ).numpy()[:, :, 1]
    mp = p1.mean(1)
    err = ((mp >= 0.5).astype(np.int64) != y).astype(np.int64)
    jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
    var = p1.var(1)
    return {
        "acc": float(1.0 - err.mean()),
        "zs_auc": float(roc_auc_score(y, mp)),
        "var": float(roc_auc_score(err, var)),
        "jsd": float(roc_auc_score(err, jsd)),
        "aurc": compute_aurc(err, jsd),
        "eaurc": compute_eaurc(err, jsd),
        "fpr95": compute_fpr95(err, jsd),
    }


@torch.no_grad()
def main():
    canon, groups = load_tb_prompts()

    # 1. BiomedCLIP: latency + 3-seed TTA
    model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    all_p = groups["all"]
    pn = model.encode_text(tok([p[0] for p in all_p]).to(DEVICE))
    pp = model.encode_text(tok([p[1] for p in all_p]).to(DEVICE))
    pn, pp = (pn / pn.norm(dim=-1, keepdim=True)).cpu(), (pp / pp.norm(dim=-1, keepdim=True)).cpu()
    cn = model.encode_text(tok([canon["neg"]]).to(DEVICE))
    cp = model.encode_text(tok([canon["pos"]]).to(DEVICE))
    cn, cp = (cn / cn.norm(dim=-1, keepdim=True)).cpu()[0], (cp / cp.norm(dim=-1, keepdim=True)).cpu()[0]

    m_paths, _ = load_cxr_dataset("data/cxr/montgomery")
    benchmark_latency(model, preprocess, m_paths[0], pn, pp, ls)

    print("\n--- BiomedCLIP 3-Seed CXR Image-TTA ---")
    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        for mode in ["standard", "safe"]:
            res = []
            for seed in [42, 123, 2025]:
                cpth = f"cache/biomedclip_tta_{mode}_{ds}.pt" if seed == 42 else f"cache/biomedclip_tta_{mode}_{ds}_s{seed}.pt"
                tta = get_tta_embeddings(model.encode_image, paths, mode, seed, cpth)
                res.append(score_tta(tta, y, cn, cp, ls))
            print(
                f"{ds:<10} {mode:<8} | JSD={np.mean([r['jsd'] for r in res]):.4f}±{np.std([r['jsd'] for r in res]):.3f} "
                f"| AURC={np.mean([r['aurc'] for r in res]):.4f}±{np.std([r['aurc'] for r in res]):.3f} "
                f"| E-AURC={np.mean([r['eaurc'] for r in res]):.4f}±{np.std([r['eaurc'] for r in res]):.3f}"
            )
    del model
    torch.cuda.empty_cache()

    # 2. OpenAI CLIP & PubMedCLIP single-seed CXR TTA
    print("\n--- OpenAI CLIP & PubMedCLIP CXR Image-TTA ---")
    m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    m = m.to(DEVICE).eval()
    ls = m.logit_scale.exp().item()
    cn = m.encode_text(tok([canon["neg"]]).to(DEVICE))
    cp = m.encode_text(tok([canon["pos"]]).to(DEVICE))
    cn, cp = (cn / cn.norm(dim=-1, keepdim=True)).cpu()[0], (cp / cp.norm(dim=-1, keepdim=True)).cpu()[0]
    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        for mode in ["standard", "safe"]:
            tta = get_tta_embeddings(m.encode_image, paths, mode, 42, f"cache/openaiclip_tta_{mode}_{ds}.pt")
            r = score_tta(tta, y, cn, cp, ls)
            print(f"openaiclip {ds:<10} {mode:<8} | Acc={r['acc']:.3f} Var={r['var']:.4f} JSD={r['jsd']:.4f} AURC={r['aurc']:.4f}")
    del m
    torch.cuda.empty_cache()

    pm = CLIPModel.from_pretrained(PUBMEDCLIP_ID).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(PUBMEDCLIP_ID)
    ls = pm.logit_scale.exp().item()

    def enc_pm_img(x):
        f = pm.get_image_features(pixel_values=x)
        return f if isinstance(f, torch.Tensor) else f.pooler_output

    def enc_pm_txt(t):
        f = pm.get_text_features(**proc(text=[t], return_tensors="pt", padding=True, truncation=True).to(DEVICE))
        f = f if isinstance(f, torch.Tensor) else f.pooler_output
        return (f / f.norm(dim=-1, keepdim=True)).cpu()[0]

    cn, cp = enc_pm_txt(canon["neg"]), enc_pm_txt(canon["pos"])
    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        for mode in ["standard", "safe"]:
            tta = get_tta_embeddings(enc_pm_img, paths, mode, 42, f"cache/pubmedclip_tta_{mode}_{ds}.pt")
            r = score_tta(tta, y, cn, cp, ls)
            print(f"pubmedclip {ds:<10} {mode:<8} | Acc={r['acc']:.3f} Var={r['var']:.4f} JSD={r['jsd']:.4f} AURC={r['aurc']:.4f}")


if __name__ == "__main__":
    main()
