import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import torch
import numpy as np
import open_clip
from PIL import Image
from torchvision import transforms as T
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_ham5, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy,
    cc_zscore, cc_percentile, delong_p_value,
    cluster_bootstrap_ci, cluster_bootstrap_diff_p, holm_bonferroni,
)


@torch.no_grad()
def benchmark_fair_latency(model, preprocess, pn, pp, ls, img_path, n_warmup=10, n_eval=50):
    """Compare single-pass PD vs Sequential & Batched TTA (K=2,4,8,16) in both FP32 and FP16."""
    base_img = Image.open(img_path).convert("RGB").resize((256, 256))
    safe_tf = T.Compose([
        T.RandomAffine(degrees=5, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        preprocess,
    ])
    pn_g, pp_g = pn.to(DEVICE), pp.to(DEVICE)

    def _bench(fn):
        for _ in range(n_warmup):
            fn()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(n_eval):
            t0 = time.perf_counter()
            fn()
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEVICE == "cuda" else 0.0
        return {
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "vram_mb": float(vram),
        }

    out = {}
    for prec, use_amp in [("fp32", False), ("fp16", True)]:
        out[prec] = {}
        # Single-pass PD
        def _pd():
            x = preprocess(base_img).unsqueeze(0).to(DEVICE)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                v = model.encode_image(x)
                v = v / v.norm(dim=-1, keepdim=True)
                _ = torch.softmax(torch.stack([v @ pn_g.T, v @ pp_g.T], dim=-1) * ls, dim=-1)

        out[prec]["pd_1x"] = _bench(_pd)

        for k in [2, 4, 8, 16]:
            # Batched K-view TTA (stack K views into one GPU batch)
            def _tta_batched(k=k):
                xs = torch.stack([safe_tf(base_img) for _ in range(k)], dim=0).to(DEVICE)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    v = model.encode_image(xs)
                    v = v / v.norm(dim=-1, keepdim=True)
                    _ = torch.softmax(torch.stack([v @ pn_g[0], v @ pp_g[0]], dim=-1) * ls, dim=-1)

            out[prec][f"tta_batched_{k}x"] = _bench(_tta_batched)

        # Sequential 16x TTA for direct reference
        def _tta_seq16():
            vs = []
            for _ in range(16):
                x = safe_tf(base_img).unsqueeze(0).to(DEVICE)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    v = model.encode_image(x)
                    vs.append(v / v.norm(dim=-1, keepdim=True))
            v = torch.cat(vs, dim=0)
            _ = torch.softmax(torch.stack([v @ pn_g[0], v @ pp_g[0]], dim=-1) * ls, dim=-1)

        out[prec]["tta_seq_16x"] = _bench(_tta_seq16)
    return out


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

    results = {}

    # 1. HAM10000 5-class lesion-clustered bootstrap (1,191 unique lesions)
    ds_h5, y_h5 = load_ham5()
    lesion_ids = np.array(ds_h5["lesion_id"])
    emb_h5 = torch.load("cache/biomedclip_ham5.pt", map_location="cpu", weights_only=True)
    _, _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    p_c_h5 = torch.softmax((emb_h5 @ mc_txt[0].T) * ls, dim=-1).numpy()
    err_c_h5 = (p_c_h5.argmax(1) != y_h5).astype(np.int64)
    msp_c_h5 = 1.0 - p_c_h5.max(1)
    probs_h5 = torch.softmax(torch.einsum("nd,mcd->nmc", emb_h5, mc_txt) * ls, dim=-1).numpy()
    jsd_h5 = multiclass_entropy(probs_h5.mean(1)) - multiclass_entropy(probs_h5).mean(1)

    h5_jsd_ci = cluster_bootstrap_ci(err_c_h5, jsd_h5, lesion_ids, roc_auc_score, n_boot=2000)
    h5_msp_ci = cluster_bootstrap_ci(err_c_h5, msp_c_h5, lesion_ids, roc_auc_score, n_boot=2000)
    h5_diff = cluster_bootstrap_diff_p(err_c_h5, jsd_h5, msp_c_h5, lesion_ids, roc_auc_score, n_boot=2000)
    results["ham5_lesion_clustered"] = {
        "n_images": int(len(y_h5)),
        "n_lesions": int(len(np.unique(lesion_ids))),
        "pd_jsd_ci": h5_jsd_ci,
        "msp_ci": h5_msp_ci,
        "diff_jsd_vs_msp": h5_diff,
    }
    print(f"HAM5 lesion-clustered ({len(np.unique(lesion_ids))} lesions): PD-JSD={h5_jsd_ci[0]:.3f} [{h5_jsd_ci[1]:.3f},{h5_jsd_ci[2]:.3f}] vs MSP={h5_msp_ci[0]:.3f} | diff={h5_diff[0]:+.3f}, p={h5_diff[1]:.3g}")

    # 2. PAD-UFES-20 1-image-per-patient sensitivity across 20 random seeds
    _, _, pad_ym, df_pad = load_pad_ufes()
    mask_p = pad_ym >= 0
    ym_p = pad_ym[mask_p]
    pids = df_pad["patient_id"].values[mask_p]
    emb_p = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[mask_p]
    tta_std_p = torch.load("cache/biomedclip_tta_standard_padufes.pt", map_location="cpu", weights_only=True)[mask_p]
    tta_safe_p = torch.load("cache/biomedclip_tta_safe_padufes.pt", map_location="cpu", weights_only=True)[mask_p]

    p_c_p = torch.softmax((emb_p @ mc_txt[0].T) * ls, dim=-1).numpy()
    err_c_p = (p_c_p.argmax(1) != ym_p).astype(np.int64)
    msp_c_p = 1.0 - p_c_p.max(1)
    probs_p = torch.softmax(torch.einsum("nd,mcd->nmc", emb_p, mc_txt) * ls, dim=-1).numpy()
    jsd_p = multiclass_entropy(probs_p.mean(1)) - multiclass_entropy(probs_p).mean(1)
    pt_std = torch.softmax(torch.einsum("nkd,cd->nkc", tta_std_p, mc_txt[0]) * ls, dim=-1).numpy()
    jsd_std_p = multiclass_entropy(pt_std.mean(1)) - multiclass_entropy(pt_std).mean(1)
    pt_safe = torch.softmax(torch.einsum("nkd,cd->nkc", tta_safe_p, mc_txt[0]) * ls, dim=-1).numpy()
    jsd_safe_p = multiclass_entropy(pt_safe.mean(1)) - multiclass_entropy(pt_safe).mean(1)

    uniq_pids = np.unique(pids)
    pid_groups = [np.where(pids == u)[0] for u in uniq_pids]
    aucs_pd, aucs_msp, aucs_safe, p_safe_list, p_msp_list = [], [], [], [], []
    for seed in range(20):
        rng = np.random.default_rng(500 + seed)
        idx = np.array([rng.choice(g) for g in pid_groups])
        e_u = err_c_p[idx]
        aucs_pd.append(roc_auc_score(e_u, jsd_p[idx]))
        aucs_msp.append(roc_auc_score(e_u, msp_c_p[idx]))
        aucs_safe.append(roc_auc_score(e_u, jsd_safe_p[idx]))
        p_safe_list.append(delong_p_value(e_u, jsd_p[idx], jsd_safe_p[idx]))
        p_msp_list.append(delong_p_value(e_u, jsd_p[idx], msp_c_p[idx]))

    results["pad_20seed_1per_patient"] = {
        "n_patients": int(len(uniq_pids)),
        "pd_jsd_mean": float(np.mean(aucs_pd)),
        "pd_jsd_std": float(np.std(aucs_pd)),
        "msp_mean": float(np.mean(aucs_msp)),
        "msp_std": float(np.std(aucs_msp)),
        "safe_tta_mean": float(np.mean(aucs_safe)),
        "safe_tta_std": float(np.std(aucs_safe)),
        "median_delong_p_vs_safe": float(np.median(p_safe_list)),
        "max_delong_p_vs_safe": float(np.max(p_safe_list)),
        "median_delong_p_vs_msp": float(np.median(p_msp_list)),
    }
    print(
        f"PAD 20-seed 1-img/patient ({len(uniq_pids)} pts): "
        f"PD-JSD={np.mean(aucs_pd):.3f}+-{np.std(aucs_pd):.3f} | "
        f"MSP={np.mean(aucs_msp):.3f}+-{np.std(aucs_msp):.3f} (med p={np.median(p_msp_list):.3g}) | "
        f"SafeTTA={np.mean(aucs_safe):.3f}+-{np.std(aucs_safe):.3f} (med p={np.median(p_safe_list):.3g}, max p={np.max(p_safe_list):.3g})"
    )

    # 3. Holm-Bonferroni correction across the primary fixed-canonical comparison family (8 primary tests)
    with open("results/summary_stats.json") as f:
        ss = json.load(f)["datasets"]
    raw_p = {
        "pad_pd_vs_std_tta": ss["pad_ufes_5class"]["fixed_canonical_clustered"]["cluster_boot_diff"]["pd_jsd_vs_std_tta"][1],
        "pad_pd_vs_safe_tta": ss["pad_ufes_5class"]["fixed_canonical_clustered"]["cluster_boot_diff"]["pd_jsd_vs_safe_tta"][1],
        "pad_pd_vs_msp": ss["pad_ufes_5class"]["fixed_canonical_clustered"]["cluster_boot_diff"]["pd_jsd_vs_msp"][1],
        "ham5_pd_vs_msp": h5_diff[1],
        "shenzhen_ccpct_vs_safe_tta": ss["shenzhen"]["fixed_canonical"]["delong_p"]["cc_pct_var_vs_safe_tta"],
        "shenzhen_ccpct_vs_msp": ss["shenzhen"]["fixed_canonical"]["delong_p"]["cc_pct_var_vs_msp"],
        "montgomery_ccpct_vs_safe_tta": ss["montgomery"]["fixed_canonical"]["delong_p"]["cc_pct_var_vs_safe_tta"],
        "montgomery_ccpct_vs_msp": ss["montgomery"]["fixed_canonical"]["delong_p"]["cc_pct_var_vs_msp"],
    }
    adj_p = holm_bonferroni(raw_p)
    results["holm_primary_family"] = {k: {"raw_p": raw_p[k], "holm_p": adj_p[k]} for k in raw_p}
    print("\n=== HOLM-BONFERRONI PRIMARY FAMILY (8 tests) ===")
    for k in raw_p:
        print(f"  {k:30s}: raw_p={raw_p[k]:.3g} -> holm_p={adj_p[k]:.3g}")

    # 4. Fair FP32 & FP16 Batched vs Sequential Latency Benchmark
    tb_canon, tb_groups = load_tb_prompts()
    syn = tb_groups["syn+synm"]
    pn, pp = enc([p[0] for p in syn]), enc([p[1] for p in syn])
    sh_paths, _ = load_cxr_dataset("data/cxr/shenzhen")
    lat = benchmark_fair_latency(model, preprocess, pn, pp, ls, sh_paths[0])
    results["fair_latency"] = lat
    print("\n=== FAIR LATENCY BENCHMARK (RTX 4070 Ti, 256px) ===")
    for prec in ["fp32", "fp16"]:
        pd_m = lat[prec]["pd_1x"]["median_ms"]
        print(f"  [{prec.upper()}] PD 1x: med={pd_m:.2f}ms (p95={lat[prec]['pd_1x']['p95_ms']:.2f}ms, VRAM={lat[prec]['pd_1x']['vram_mb']:.1f}MB)")
        for k in [2, 4, 8, 16]:
            d = lat[prec][f"tta_batched_{k}x"]
            print(f"    Batched {k:2d}x TTA: med={d['median_ms']:.2f}ms (p95={d['p95_ms']:.2f}ms, speedup={d['median_ms']/pd_m:.2f}x, VRAM={d['vram_mb']:.1f}MB)")
        dsq = lat[prec]["tta_seq_16x"]
        print(f"    Seq     16x TTA: med={dsq['median_ms']:.2f}ms (speedup={dsq['median_ms']/pd_m:.2f}x)")

    with open("results/tmlr_p0_checks.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved results/tmlr_p0_checks.json")


if __name__ == "__main__":
    main()
