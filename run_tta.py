import os
import time
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import open_clip
from sklearn.metrics import roc_auc_score, average_precision_score
from run_poc import load_cxr_dataset, load_prompts, encode_prompt_pairs, binary_entropy, compute_aurc, MODEL_ID, DEVICE

K = 16
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def get_tta_transform(mode):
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
def get_tta_embeddings(model, paths, mode, cache_path, k=K):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(42)

    all_feats = []
    for p in tqdm(paths, desc=os.path.basename(cache_path)):
        img = base_resize(Image.open(p).convert("RGB"))
        views = torch.stack([tf(img) for _ in range(k)]).to(DEVICE)
        f = model.encode_image(views)
        f = f / f.norm(dim=-1, keepdim=True)
        all_feats.append(f.cpu())

    feats = torch.stack(all_feats, dim=0)  # (N, K, D)
    torch.save(feats, cache_path)
    return feats


@torch.no_grad()
def benchmark_latency(model, preprocess, sample_path, p_neg, p_pos, logit_scale, n_warmup=10, n_runs=50):
    img = T.Resize(256)(Image.open(sample_path).convert("RGB"))
    p_neg_g = p_neg.to(DEVICE)
    p_pos_g = p_pos.to(DEVICE)
    c_neg_g = p_neg_g[:1]
    c_pos_g = p_pos_g[:1]

    # 1) Single-pass + Prompt Disagreement (18 cached prompts)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        x = preprocess(img).unsqueeze(0).to(DEVICE)
        f = model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ p_neg_g.T, f @ p_pos_g.T], dim=-1) * logit_scale, dim=-1)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_runs):
        x = preprocess(img).unsqueeze(0).to(DEVICE)
        f = model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ p_neg_g.T, f @ p_pos_g.T], dim=-1) * logit_scale, dim=-1)
    torch.cuda.synchronize()
    pd_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    pd_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # 2) 16x Image-TTA (standard)
    tf = get_tta_transform("standard")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        views = torch.stack([tf(img) for _ in range(K)]).to(DEVICE)
        f = model.encode_image(views)
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ c_neg_g.T, f @ c_pos_g.T], dim=-1) * logit_scale, dim=-1)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_runs):
        views = torch.stack([tf(img) for _ in range(K)]).to(DEVICE)
        f = model.encode_image(views)
        f = f / f.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([f @ c_neg_g.T, f @ c_pos_g.T], dim=-1) * logit_scale, dim=-1)
    torch.cuda.synchronize()
    tta_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    tta_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

    print(f"\n=== LATENCY BENCHMARK (batch=1, RTX GPU, K={K} views vs M={len(p_neg)} cached prompts) ===")
    print(f"Prompt Disagreement: {pd_ms:6.2f} ms/img | Peak VRAM: {pd_mem:7.1f} MB")
    print(f"Image-TTA ({K}x):     {tta_ms:6.2f} ms/img | Peak VRAM: {tta_mem:7.1f} MB")
    print(f"Speedup:             {tta_ms / pd_ms:6.2f}x faster")


def eval_tta(ds_name, ds_dir, model, c_neg, c_pos, logit_scale):
    paths, y_true = load_cxr_dataset(ds_dir)
    img_emb = torch.load(f"cache/biomedclip_{ds_name}.pt", map_location="cpu", weights_only=True)

    c_logits = torch.stack([img_emb @ c_neg[0], img_emb @ c_pos[0]], dim=-1) * logit_scale
    c_probs = torch.softmax(c_logits, dim=-1).numpy()
    c_pred = c_probs.argmax(axis=1)
    c_err = (c_pred != y_true).astype(np.int64)

    print(f"\n================ TTA: {ds_name.upper()} (N={len(y_true)}) ================")
    for mode in ["standard", "safe"]:
        tta_emb = get_tta_embeddings(model, paths, mode, f"cache/biomedclip_tta_{mode}_{ds_name}.pt")
        # (N, K, D) @ (D,) -> (N, K)
        s_neg = torch.einsum("nkd,d->nk", tta_emb, c_neg[0])
        s_pos = torch.einsum("nkd,d->nk", tta_emb, c_pos[0])
        logits = torch.stack([s_neg, s_pos], dim=-1) * logit_scale
        probs = torch.softmax(logits, dim=-1).numpy()
        p1 = probs[:, :, 1]  # (N, K)

        mean_p1 = p1.mean(axis=1)
        tta_pred = (mean_p1 >= 0.5).astype(np.int64)
        tta_err = (tta_pred != y_true).astype(np.int64)

        var = p1.var(axis=1)
        jsd = binary_entropy(mean_p1) - binary_entropy(p1).mean(axis=1)
        flip_c = ((p1 >= 0.5).astype(np.int64) != c_pred[:, None]).mean(axis=1)
        flip_t = ((p1 >= 0.5).astype(np.int64) != tta_pred[:, None]).mean(axis=1)
        msp_t = 1.0 - np.maximum(mean_p1, 1.0 - mean_p1)

        print(f"\n[{mode.upper()} TTA] Acc: {(tta_pred == y_true).mean():.4f} (Canon: {(c_pred == y_true).mean():.4f}), ZS_AUC: {roc_auc_score(y_true, mean_p1):.4f}")
        print(f"  vs Canon Err -> Var: {roc_auc_score(c_err, var):.4f} | JSD: {roc_auc_score(c_err, jsd):.4f} | Flip: {roc_auc_score(c_err, flip_c):.4f} | AURC(JSD): {compute_aurc(c_err, jsd):.4f}")
        print(f"  vs TTA Err   -> MSP: {roc_auc_score(tta_err, msp_t):.4f} | Var: {roc_auc_score(tta_err, var):.4f} | JSD: {roc_auc_score(tta_err, jsd):.4f} | Flip: {roc_auc_score(tta_err, flip_t):.4f} | AURC(JSD): {compute_aurc(tta_err, jsd):.4f}")


def main():
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    logit_scale = model.logit_scale.exp().item()

    canon, pairs = load_prompts("prompts_tb.yaml")
    c_neg, c_pos = encode_prompt_pairs(model, tokenizer, [("canon", canon["neg"], canon["pos"])])
    p_neg, p_pos = encode_prompt_pairs(model, tokenizer, pairs)

    m_paths, _ = load_cxr_dataset("data/cxr/montgomery")
    benchmark_latency(model, preprocess, m_paths[0], p_neg, p_pos, logit_scale)

    for ds in ["montgomery", "shenzhen"]:
        eval_tta(ds, os.path.join("data", "cxr", ds), model, c_neg, c_pos, logit_scale)


if __name__ == "__main__":
    main()
