import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import torch
import numpy as np
import open_clip
from PIL import Image
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc,
    znorm, cc_zscore, cc_percentile, shrinkage_cc,
)


def batch_ccpd_scores(scores, preds, batch_size, mode="zscore", lam=1.0, min_class_n=4, rng=None):
    n = len(scores)
    perm = rng.permutation(n) if rng is not None else np.arange(n)
    out = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        s_b, p_b = scores[idx], preds[idx]
        if len(idx) < 4:
            out[idx] = znorm(s_b) if len(idx) > 1 else 0.0
            continue
        z_g = znorm(s_b)
        if mode == "percentile":
            z_c = np.zeros_like(s_b, dtype=np.float64)
            for c in np.unique(p_b):
                m = p_b == c
                if m.sum() >= min_class_n:
                    z_c[m] = cc_percentile(s_b[m], np.zeros(m.sum(), dtype=np.int64))
                else:
                    # fallback to global percentile rank when class count is too small
                    z_c[m] = cc_percentile(s_b, np.zeros(len(s_b), dtype=np.int64))[m]
            out[idx] = z_c
        else:
            z_c = np.zeros_like(s_b, dtype=np.float64)
            for c in np.unique(p_b):
                m = p_b == c
                if m.sum() >= min_class_n:
                    sc = s_b[m]
                    z_c[m] = (sc - sc.mean()) / (sc.std() + 1e-8)
                else:
                    z_c[m] = z_g[m]
            out[idx] = (1.0 - lam) * z_g + lam * z_c
    return out


def streaming_ccpd_scores(scores, preds, window=64, lam=1.0, min_class_n=5, rng=None):
    """Strictly causal online rolling-buffer CC-PD: score sample i using ONLY past samples, then update buffer."""
    n = len(scores)
    perm = rng.permutation(n) if rng is not None else np.arange(n)
    out = np.zeros(n, dtype=np.float64)
    buf_s, buf_p = [], []
    for pos, i in enumerate(perm):
        s_i, p_i = float(scores[i]), int(preds[i])
        # 1. Score using strictly past samples (0..pos-1)
        if len(buf_s) < 4:
            out[i] = 0.0
        else:
            bs = np.asarray(buf_s, dtype=np.float64)
            bp = np.asarray(buf_p, dtype=np.int64)
            z_g = (s_i - bs.mean()) / (bs.std() + 1e-8)
            mc = bp == p_i
            if mc.sum() >= min_class_n:
                sc = bs[mc]
                z_c = (s_i - sc.mean()) / (sc.std() + 1e-8)
            else:
                z_c = z_g
            out[i] = (1.0 - lam) * z_g + lam * z_c
        # 2. Update rolling buffer AFTER scoring
        buf_s.append(s_i)
        buf_p.append(p_i)
        if len(buf_s) > window:
            buf_s.pop(0)
            buf_p.pop(0)
    return out


@torch.no_grad()
def benchmark_e2e_latency(model, preprocess, pn, pp, ls, img_paths, n_warmup=10, n_eval=100, window=64):
    """Wall-clock single-image latency including GPU vision pass + cached text matmul + JSD + online CC-PD."""
    pn_g, pp_g = pn.to(DEVICE), pp.to(DEVICE)
    imgs = [Image.open(p).convert("RGB") for p in img_paths[:n_eval]]

    # Warmup
    for img in imgs[:n_warmup]:
        x = preprocess(img).unsqueeze(0).to(DEVICE)
        v = model.encode_image(x)
        v = v / v.norm(dim=-1, keepdim=True)
        _ = torch.softmax(torch.stack([v @ pn_g.T, v @ pp_g.T], dim=-1) * ls, dim=-1)
    if DEVICE == "cuda":
        torch.cuda.synchronize()

    buf_s, buf_p = [], []
    t_pd_only, t_e2e_ccpd = [], []
    for img in imgs:
        t0 = time.perf_counter()
        x = preprocess(img).unsqueeze(0).to(DEVICE)
        v = model.encode_image(x)
        v = v / v.norm(dim=-1, keepdim=True)
        p1 = torch.softmax(torch.stack([v @ pn_g.T, v @ pp_g.T], dim=-1) * ls, dim=-1)[0, :, 1].cpu().numpy()
        mp = float(p1.mean())
        jsd = float(binary_entropy(mp) - binary_entropy(p1).mean())
        pred = int(mp >= 0.5)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        # Causal CC-PD rolling-buffer update
        buf_s.append(jsd)
        buf_p.append(pred)
        if len(buf_s) > window:
            buf_s.pop(0)
            buf_p.pop(0)
        bs = np.asarray(buf_s, dtype=np.float64)
        bp = np.asarray(buf_p, dtype=np.int64)
        if len(bs) >= 4:
            mc = bp == pred
            if mc.sum() >= 5:
                sc = bs[mc]
                _ = (jsd - sc.mean()) / (sc.std() + 1e-8)
            else:
                _ = (jsd - bs.mean()) / (bs.std() + 1e-8)
        t2 = time.perf_counter()

        t_pd_only.append((t1 - t0) * 1000.0)
        t_e2e_ccpd.append((t2 - t0) * 1000.0)

    return {
        "n_eval": len(imgs),
        "pd_only_ms_mean": float(np.mean(t_pd_only)),
        "pd_only_ms_std": float(np.std(t_pd_only)),
        "e2e_ccpd_ms_mean": float(np.mean(t_e2e_ccpd)),
        "e2e_ccpd_ms_std": float(np.std(t_e2e_ccpd)),
        "ccpd_overhead_ms": float(np.mean(t_e2e_ccpd) - np.mean(t_pd_only)),
    }


@torch.no_grad()
def main():
    os.makedirs("results", exist_ok=True)
    model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    tb_canon, tb_groups = load_tb_prompts()
    cn, cp = enc([tb_canon["neg"]])[0], enc([tb_canon["pos"]])[0]
    syn = tb_groups["syn+synm"]
    pn, pp = enc([p[0] for p in syn]), enc([p[1] for p in syn])

    sh_paths, y_sh = load_cxr_dataset("data/cxr/shenzhen")
    emb_sh = torch.load("cache/biomedclip_shenzhen.pt", map_location="cpu", weights_only=True)

    # Fixed canonical classifier on Shenzhen
    p_canon = torch.softmax(torch.stack([emb_sh @ cn, emb_sh @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
    pred_canon = (p_canon >= 0.5).astype(np.int64)
    err_canon = (pred_canon != y_sh).astype(np.int64)

    # Prompt ensemble on Shenzhen
    p1_pd = torch.softmax(torch.stack([emb_sh @ pn.T, emb_sh @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    mp_pd = p1_pd.mean(1)
    pred_pd = (mp_pd >= 0.5).astype(np.int64)
    err_pd = (pred_pd != y_sh).astype(np.int64)
    var_pd = p1_pd.var(1)
    jsd_pd = binary_entropy(mp_pd) - binary_entropy(p1_pd).mean(1)

    results = {"shenzhen_batch_ablation": {}, "shenzhen_streaming": {}, "shenzhen_class_skew": {}, "latency_e2e": {}}

    # 1. Batch-size ablation (20 random orderings per batch size)
    batch_sizes = [16, 32, 64, 128, 256, len(y_sh)]
    print("=== SHENZHEN CC-PD BATCH-SIZE ABLATION (Fixed Canonical Error, 20 seeds) ===")
    for bs in batch_sizes:
        aucs_z1, aucs_z05, aucs_pct = [], [], []
        aucs_z1_own = []
        n_rep = 1 if bs == len(y_sh) else 20
        for seed in range(n_rep):
            rng = np.random.default_rng(100 + seed)
            s_z1 = batch_ccpd_scores(jsd_pd, pred_canon, bs, mode="zscore", lam=1.0, rng=rng)
            s_z05 = batch_ccpd_scores(jsd_pd, pred_canon, bs, mode="zscore", lam=0.5, rng=rng)
            s_pct = batch_ccpd_scores(var_pd, pred_canon, bs, mode="percentile", lam=1.0, rng=rng)
            s_z1_own = batch_ccpd_scores(var_pd, pred_pd, bs, mode="percentile", lam=1.0, rng=rng)
            aucs_z1.append(roc_auc_score(err_canon, s_z1))
            aucs_z05.append(roc_auc_score(err_canon, s_z05))
            aucs_pct.append(roc_auc_score(err_canon, s_pct))
            aucs_z1_own.append(roc_auc_score(err_pd, s_z1_own))
        results["shenzhen_batch_ablation"][str(bs)] = {
            "cc_z_jsd_lam1_mean": float(np.mean(aucs_z1)),
            "cc_z_jsd_lam1_std": float(np.std(aucs_z1)),
            "cc_z_jsd_lam05_mean": float(np.mean(aucs_z05)),
            "cc_z_jsd_lam05_std": float(np.std(aucs_z05)),
            "cc_pct_var_mean": float(np.mean(aucs_pct)),
            "cc_pct_var_std": float(np.std(aucs_pct)),
            "own_cc_pct_var_mean": float(np.mean(aucs_z1_own)),
            "own_cc_pct_var_std": float(np.std(aucs_z1_own)),
        }
        print(
            f"  B={bs:3d}: CC-Z(lam=1)={np.mean(aucs_z1):.3f}+-{np.std(aucs_z1):.3f} | "
            f"CC-Z(lam=0.5)={np.mean(aucs_z05):.3f}+-{np.std(aucs_z05):.3f} | "
            f"CC-Pct(canon)={np.mean(aucs_pct):.3f}+-{np.std(aucs_pct):.3f} | "
            f"CC-Pct(own)={np.mean(aucs_z1_own):.3f}+-{np.std(aucs_z1_own):.3f}"
        )

    # 2. Online causal streaming rolling-buffer (no future leakage)
    print("\n=== SHENZHEN ONLINE CAUSAL STREAMING CC-PD (20 random streams) ===")
    for w in [32, 64, 128, 256]:
        aucs_w1, aucs_w05 = [], []
        for seed in range(20):
            rng = np.random.default_rng(200 + seed)
            s1 = streaming_ccpd_scores(jsd_pd, pred_canon, window=w, lam=1.0, rng=rng)
            s05 = streaming_ccpd_scores(jsd_pd, pred_canon, window=w, lam=0.5, rng=rng)
            aucs_w1.append(roc_auc_score(err_canon, s1))
            aucs_w05.append(roc_auc_score(err_canon, s05))
        results["shenzhen_streaming"][str(w)] = {
            "lam1_mean": float(np.mean(aucs_w1)),
            "lam1_std": float(np.std(aucs_w1)),
            "lam05_mean": float(np.mean(aucs_w05)),
            "lam05_std": float(np.std(aucs_w05)),
        }
        print(f"  Window={w:3d}: lam=1.0 -> {np.mean(aucs_w1):.3f}+-{np.std(aucs_w1):.3f} | lam=0.5 -> {np.mean(aucs_w05):.3f}+-{np.std(aucs_w05):.3f}")

    # 3. Class-prevalence skew stress test (10%, 30%, 50%, 70%, 90% TB prevalence)
    print("\n=== SHENZHEN PREVALENCE SKEW STRESS TEST (Fixed Canonical Error, 20 draws of N=200) ===")
    pos_idx = np.where(y_sh == 1)[0]
    neg_idx = np.where(y_sh == 0)[0]
    for prev in [0.1, 0.3, 0.5, 0.7, 0.9]:
        raw_a, cc_a, msp_a = [], [], []
        msp_c = 1.0 - np.maximum(p_canon, 1.0 - p_canon)
        n_pos = int(round(200 * prev))
        n_neg = 200 - n_pos
        for seed in range(20):
            rng = np.random.default_rng(300 + seed)
            idx = np.concatenate([rng.choice(pos_idx, n_pos, replace=False), rng.choice(neg_idx, n_neg, replace=False)])
            e_s = err_canon[idx]
            if e_s.min() == e_s.max():
                continue
            raw_a.append(roc_auc_score(e_s, jsd_pd[idx]))
            cc_a.append(roc_auc_score(e_s, cc_zscore(jsd_pd[idx], pred_canon[idx])))
            msp_a.append(roc_auc_score(e_s, msp_c[idx]))
        results["shenzhen_class_skew"][f"{prev:.1f}"] = {
            "raw_jsd_mean": float(np.mean(raw_a)),
            "cc_z_jsd_mean": float(np.mean(cc_a)),
            "msp_mean": float(np.mean(msp_a)),
        }
        print(f"  TB prev={prev:.1f}: Raw JSD={np.mean(raw_a):.3f} | CC-Z-JSD={np.mean(cc_a):.3f} | MSP={np.mean(msp_a):.3f}")

    # 4. Fixed lambda=0.5 across all 5 tasks (no target-side tuning!)
    print("\n=== FIXED LAMBDA=0.5 ZERO-TUNING CHECK ACROSS ALL TASKS ===")
    # Montgomery
    _, y_m = load_cxr_dataset("data/cxr/montgomery")
    emb_m = torch.load("cache/biomedclip_montgomery.pt", map_location="cpu", weights_only=True)
    p_m_c = torch.softmax(torch.stack([emb_m @ cn, emb_m @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
    pred_m_c = (p_m_c >= 0.5).astype(np.int64)
    err_m_c = (pred_m_c != y_m).astype(np.int64)
    p1_m = torch.softmax(torch.stack([emb_m @ pn.T, emb_m @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    jsd_m = binary_entropy(p1_m.mean(1)) - binary_entropy(p1_m).mean(1)

    # PAD-UFES-20 5-class
    _, _, pad_ym, _ = load_pad_ufes()
    mask_p = pad_ym >= 0
    ym_p = pad_ym[mask_p]
    emb_p = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[mask_p]
    _, _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)
    p_p_c = torch.softmax((emb_p @ mc_txt[0].T) * ls, dim=-1).numpy()
    pred_p_c = p_p_c.argmax(1)
    err_p_c = (pred_p_c != ym_p).astype(np.int64)
    probs_p = torch.softmax(torch.einsum("nd,mcd->nmc", emb_p, mc_txt) * ls, dim=-1).numpy()
    jsd_p = multiclass_entropy(probs_p.mean(1)) - multiclass_entropy(probs_p).mean(1)

    fixed_lam = {}
    for name, err_v, jsd_v, pred_v in [
        ("montgomery", err_m_c, jsd_m, pred_m_c),
        ("shenzhen", err_canon, jsd_pd, pred_canon),
        ("pad_ufes_5class", err_p_c, jsd_p, pred_p_c),
    ]:
        fixed_lam[name] = {}
        for lam in [0.0, 0.5, 1.0]:
            s = shrinkage_cc(jsd_v, pred_v, lam)
            fixed_lam[name][str(lam)] = {
                "auroc": float(roc_auc_score(err_v, s)),
                "eaurc": compute_eaurc(err_v, s),
            }
        print(
            f"  {name:16s}: lam=0.0 -> {fixed_lam[name]['0.0']['auroc']:.3f} (E-AURC {fixed_lam[name]['0.0']['eaurc']:.3f}) | "
            f"lam=0.5 -> {fixed_lam[name]['0.5']['auroc']:.3f} (E-AURC {fixed_lam[name]['0.5']['eaurc']:.3f}) | "
            f"lam=1.0 -> {fixed_lam[name]['1.0']['auroc']:.3f} (E-AURC {fixed_lam[name]['1.0']['eaurc']:.3f})"
        )
    results["fixed_lambda_check"] = fixed_lam

    # 5. End-to-end latency benchmark (GPU pass + text matmul + JSD + online CC-PD)
    print("\n=== END-TO-END LATENCY BENCHMARK (N=100 Shenzhen CXRs, batch=1) ===")
    lat = benchmark_e2e_latency(model, preprocess, pn, pp, ls, sh_paths, n_warmup=10, n_eval=100, window=64)
    results["latency_e2e"] = lat
    print(
        f"  PD-only: {lat['pd_only_ms_mean']:.2f} +- {lat['pd_only_ms_std']:.2f} ms | "
        f"E2E PD+CC-PD(rolling W=64): {lat['e2e_ccpd_ms_mean']:.2f} +- {lat['e2e_ccpd_ms_std']:.2f} ms | "
        f"CC-PD overhead: {lat['ccpd_overhead_ms']:.4f} ms"
    )

    with open("results/ccpd_stress.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved results/ccpd_stress.json")


if __name__ == "__main__":
    main()
