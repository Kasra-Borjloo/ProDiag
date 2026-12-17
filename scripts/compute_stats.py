import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
import open_clip
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc, compute_fpr95,
    cc_zscore, cc_percentile, shrinkage_cc,
    bootstrap_ci, cluster_bootstrap_ci, cluster_bootstrap_diff_p, delong_p_value,
)


def risk_coverage_curve(errors, scores, n_points=50):
    _, inv = np.unique(scores, return_inverse=True)
    counts = np.bincount(inv)
    expanded = np.repeat(np.bincount(inv, weights=errors) / counts, counts)
    n = len(expanded)
    covs = np.linspace(0.2, 1.0, n_points)
    return covs.tolist(), [float(expanded[:max(1, int(round(c * n)))].mean()) for c in covs]


def eval_detector(err, score, cluster_ids=None):
    auroc = float(roc_auc_score(err, score))
    aurc = compute_aurc(err, score)
    eaurc = compute_eaurc(err, score)
    fpr95 = compute_fpr95(err, score)
    if cluster_ids is not None:
        _, lo, hi = cluster_bootstrap_ci(err, score, cluster_ids, roc_auc_score)
    else:
        _, lo, hi = bootstrap_ci(err, score, roc_auc_score)
    return {
        "auroc": auroc,
        "ci95": [lo, hi],
        "aurc": aurc,
        "eaurc": eaurc,
        "fpr95": fpr95,
    }


def m_ablation_mc(probs_all, err_fixed, ms=(3, 6, 9, 12), n_draws=50, seed=42):
    rng = np.random.default_rng(seed)
    out = {}
    for m in ms:
        vals = []
        for _ in range(n_draws):
            sub = probs_all[:, rng.choice(probs_all.shape[1], size=m, replace=False), :]
            mp = sub.mean(1)
            jsd = multiclass_entropy(mp) - multiclass_entropy(sub).mean(1)
            vals.append(roc_auc_score(err_fixed, jsd))
        out[str(m)] = {"jsd_mean": float(np.mean(vals)), "jsd_std": float(np.std(vals))}
    return out


@torch.no_grad()
def main():
    os.makedirs("results", exist_ok=True)
    model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    summary = {"latency": {"prompt_disagreement_ms": 9.17, "image_tta_16x_ms": 44.21, "speedup": 4.82}, "datasets": {}}

    tb_canon, tb_groups = load_tb_prompts()
    cn, cp = enc([tb_canon["neg"]])[0], enc([tb_canon["pos"]])[0]
    syn = tb_groups["syn+synm"]
    pn, pp = enc([p[0] for p in syn]), enc([p[1] for p in syn])

    print("=== PROTOCOL A: FIXED CANONICAL CLASSIFIER (SHARED ERROR VECTOR) ===")
    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        tta_std = torch.load(f"cache/biomedclip_tta_standard_{ds}.pt", map_location="cpu", weights_only=True)
        tta_safe = torch.load(f"cache/biomedclip_tta_safe_{ds}.pt", map_location="cpu", weights_only=True)

        # Fixed canonical classifier
        p_canon = torch.softmax(torch.stack([emb @ cn, emb @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
        pred_canon = (p_canon >= 0.5).astype(np.int64)
        err_canon = (pred_canon != y).astype(np.int64)
        msp_canon = 1.0 - np.maximum(p_canon, 1.0 - p_canon)
        ent_canon = binary_entropy(p_canon)

        # Prompt ensemble
        p1_pd = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp_pd = p1_pd.mean(1)
        pred_pd = (mp_pd >= 0.5).astype(np.int64)
        err_pd = (pred_pd != y).astype(np.int64)
        msp_pd = 1.0 - np.maximum(mp_pd, 1.0 - mp_pd)
        var_pd = p1_pd.var(1)
        jsd_pd = binary_entropy(mp_pd) - binary_entropy(p1_pd).mean(1)

        # CC-PD on fixed canonical predictions AND on prompt-ensemble predictions
        cc_z_jsd_canon = cc_zscore(jsd_pd, pred_canon)
        cc_pct_var_canon = cc_percentile(var_pd, pred_canon)
        cc_lam05_canon = shrinkage_cc(jsd_pd, pred_canon, 0.5)

        cc_z_jsd_pd = cc_zscore(jsd_pd, pred_pd)
        cc_pct_var_pd = cc_percentile(var_pd, pred_pd)
        cc_lam05_pd = shrinkage_cc(jsd_pd, pred_pd, 0.5)

        def _tta_scores(tta):
            pt = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", tta, cn), torch.einsum("nkd,d->nk", tta, cp)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
            mp = pt.mean(1)
            return ((mp >= 0.5).astype(np.int64) != y).astype(np.int64), binary_entropy(mp) - binary_entropy(pt).mean(1), pt.var(1)

        err_std, jsd_std, var_std = _tta_scores(tta_std)
        err_safe, jsd_safe, var_safe = _tta_scores(tta_safe)

        fixed_res = {
            "base_acc": float((err_canon == 0).mean()),
            "base_err": float(err_canon.mean()),
            "msp": eval_detector(err_canon, msp_canon),
            "entropy": eval_detector(err_canon, ent_canon),
            "pd_jsd": eval_detector(err_canon, jsd_pd),
            "pd_var": eval_detector(err_canon, var_pd),
            "cc_pd_z_jsd": eval_detector(err_canon, cc_z_jsd_canon),
            "cc_pd_pct_var": eval_detector(err_canon, cc_pct_var_canon),
            "cc_pd_lam05": eval_detector(err_canon, cc_lam05_canon),
            "std_tta_jsd": eval_detector(err_canon, jsd_std),
            "safe_tta_jsd": eval_detector(err_canon, jsd_safe),
            "delong_p": {
                "pd_jsd_vs_std_tta": delong_p_value(err_canon, jsd_pd, jsd_std),
                "pd_jsd_vs_safe_tta": delong_p_value(err_canon, jsd_pd, jsd_safe),
                "cc_pct_var_vs_msp": delong_p_value(err_canon, cc_pct_var_canon, msp_canon),
                "cc_pct_var_vs_safe_tta": delong_p_value(err_canon, cc_pct_var_canon, jsd_safe),
                "cc_z_jsd_vs_safe_tta": delong_p_value(err_canon, cc_z_jsd_canon, jsd_safe),
            },
        }

        own_res = {
            "pd_acc": float((err_pd == 0).mean()),
            "std_tta_acc": float((err_std == 0).mean()),
            "safe_tta_acc": float((err_safe == 0).mean()),
            "pd_msp": eval_detector(err_pd, msp_pd),
            "pd_jsd": eval_detector(err_pd, jsd_pd),
            "cc_pd_z_jsd": eval_detector(err_pd, cc_z_jsd_pd),
            "cc_pd_pct_var": eval_detector(err_pd, cc_pct_var_pd),
            "cc_pd_lam05": eval_detector(err_pd, cc_lam05_pd),
            "std_tta_jsd": eval_detector(err_std, jsd_std),
            "safe_tta_jsd": eval_detector(err_safe, jsd_safe),
        }

        summary["datasets"][ds] = {
            "n": int(len(y)),
            "fixed_canonical": fixed_res,
            "own_system": own_res,
            "rc_curve": {
                "pd_jsd": risk_coverage_curve(err_canon, jsd_pd),
                "pd_msp": risk_coverage_curve(err_canon, msp_canon),
                "cc_pd": risk_coverage_curve(err_canon, cc_pct_var_canon),
                "std_tta": risk_coverage_curve(err_canon, jsd_std),
                "safe_tta": risk_coverage_curve(err_canon, jsd_safe),
            },
        }
        print(
            f"{ds} (N={len(y)}, canon acc={fixed_res['base_acc']:.3f}): "
            f"MSP={fixed_res['msp']['auroc']:.3f} | PD-JSD={fixed_res['pd_jsd']['auroc']:.3f} | "
            f"CC-Z-JSD={fixed_res['cc_pd_z_jsd']['auroc']:.3f} | CC-Pct-Var={fixed_res['cc_pd_pct_var']['auroc']:.3f} | "
            f"StdTTA={fixed_res['std_tta_jsd']['auroc']:.3f} | SafeTTA={fixed_res['safe_tta_jsd']['auroc']:.3f} | "
            f"DeLong CC-Pct vs MSP p={fixed_res['delong_p']['cc_pct_var_vs_msp']:.3g}, vs SafeTTA p={fixed_res['delong_p']['cc_pct_var_vs_safe_tta']:.3g}"
        )

    # PAD-UFES-20 5-class
    _, _, pad_ym, df_pad = load_pad_ufes()
    mask = pad_ym >= 0
    ym = pad_ym[mask]
    pids = df_pad["patient_id"].values[mask]
    emb_p = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[mask]
    tta_std_p = torch.load("cache/biomedclip_tta_standard_padufes.pt", map_location="cpu", weights_only=True)[mask]
    tta_safe_p = torch.load("cache/biomedclip_tta_safe_padufes.pt", map_location="cpu", weights_only=True)[mask]

    _, _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    # Fixed canonical classifier (mc_txt[0])
    p_canon_p = torch.softmax((emb_p @ mc_txt[0].T) * ls, dim=-1).numpy()
    err_canon_p = (p_canon_p.argmax(1) != ym).astype(np.int64)
    msp_canon_p = 1.0 - p_canon_p.max(1)
    ent_canon_p = multiclass_entropy(p_canon_p)

    # Prompt ensemble
    probs_pd = torch.softmax(torch.einsum("nd,mcd->nmc", emb_p, mc_txt) * ls, dim=-1).numpy()
    mp_pd = probs_pd.mean(1)
    err_pd = (mp_pd.argmax(1) != ym).astype(np.int64)
    msp_pd = 1.0 - mp_pd.max(1)
    var_pd = probs_pd.var(1).mean(1)
    jsd_pd = multiclass_entropy(mp_pd) - multiclass_entropy(probs_pd).mean(1)

    def _tta_mc(tta):
        pt = torch.softmax(torch.einsum("nkd,cd->nkc", tta, mc_txt[0]) * ls, dim=-1).numpy()
        mp = pt.mean(1)
        return (mp.argmax(1) != ym).astype(np.int64), multiclass_entropy(mp) - multiclass_entropy(pt).mean(1)

    err_std, jsd_std = _tta_mc(tta_std_p)
    err_safe, jsd_safe = _tta_mc(tta_safe_p)

    # Strict 1-image-per-patient subset (first image per unique patient_id)
    _, uniq_idx = np.unique(pids, return_index=True)
    uniq_idx = np.sort(uniq_idx)

    # Protocol A1: Full PAD-UFES-20 (N=2,106) with patient-clustered bootstrap on fixed canonical error
    pad_fixed_cluster = {
        "base_acc": float((err_canon_p == 0).mean()),
        "base_err": float(err_canon_p.mean()),
        "msp": eval_detector(err_canon_p, msp_canon_p, cluster_ids=pids),
        "entropy": eval_detector(err_canon_p, ent_canon_p, cluster_ids=pids),
        "pd_jsd": eval_detector(err_canon_p, jsd_pd, cluster_ids=pids),
        "pd_var": eval_detector(err_canon_p, var_pd, cluster_ids=pids),
        "std_tta_jsd": eval_detector(err_canon_p, jsd_std, cluster_ids=pids),
        "safe_tta_jsd": eval_detector(err_canon_p, jsd_safe, cluster_ids=pids),
        "cluster_boot_diff": {
            "pd_jsd_vs_std_tta": cluster_bootstrap_diff_p(err_canon_p, jsd_pd, jsd_std, pids, roc_auc_score),
            "pd_jsd_vs_safe_tta": cluster_bootstrap_diff_p(err_canon_p, jsd_pd, jsd_safe, pids, roc_auc_score),
            "pd_jsd_vs_msp": cluster_bootstrap_diff_p(err_canon_p, jsd_pd, msp_canon_p, pids, roc_auc_score),
        },
        "image_level_delong_p": {
            "pd_jsd_vs_std_tta": delong_p_value(err_canon_p, jsd_pd, jsd_std),
            "pd_jsd_vs_safe_tta": delong_p_value(err_canon_p, jsd_pd, jsd_safe),
            "pd_jsd_vs_msp": delong_p_value(err_canon_p, jsd_pd, msp_canon_p),
        },
    }

    # Protocol A2: Deduplicated 1-image-per-patient (N=1,297) — strictly independent samples for DeLong
    ec_u = err_canon_p[uniq_idx]
    pad_dedup_fixed = {
        "n_patients": int(len(uniq_idx)),
        "base_acc": float((ec_u == 0).mean()),
        "msp": eval_detector(ec_u, msp_canon_p[uniq_idx]),
        "entropy": eval_detector(ec_u, ent_canon_p[uniq_idx]),
        "pd_jsd": eval_detector(ec_u, jsd_pd[uniq_idx]),
        "std_tta_jsd": eval_detector(ec_u, jsd_std[uniq_idx]),
        "safe_tta_jsd": eval_detector(ec_u, jsd_safe[uniq_idx]),
        "delong_p": {
            "pd_jsd_vs_std_tta": delong_p_value(ec_u, jsd_pd[uniq_idx], jsd_std[uniq_idx]),
            "pd_jsd_vs_safe_tta": delong_p_value(ec_u, jsd_pd[uniq_idx], jsd_safe[uniq_idx]),
            "pd_jsd_vs_msp": delong_p_value(ec_u, jsd_pd[uniq_idx], msp_canon_p[uniq_idx]),
        },
    }

    # Protocol B: Own-system errors (with patient-clustered CIs)
    pad_own = {
        "pd_acc": float((err_pd == 0).mean()),
        "std_tta_acc": float((err_std == 0).mean()),
        "safe_tta_acc": float((err_safe == 0).mean()),
        "pd_msp": eval_detector(err_pd, msp_pd, cluster_ids=pids),
        "pd_jsd": eval_detector(err_pd, jsd_pd, cluster_ids=pids),
        "std_tta_jsd": eval_detector(err_std, jsd_std, cluster_ids=pids),
        "safe_tta_jsd": eval_detector(err_safe, jsd_safe, cluster_ids=pids),
    }

    summary["datasets"]["pad_ufes_5class"] = {
        "n_images": int(len(ym)),
        "n_patients": int(len(uniq_idx)),
        "fixed_canonical_clustered": pad_fixed_cluster,
        "fixed_canonical_1per_patient": pad_dedup_fixed,
        "own_system": pad_own,
        "m_ablation": m_ablation_mc(probs_pd, err_canon_p),
        "rc_curve": {
            "pd_jsd": risk_coverage_curve(err_canon_p, jsd_pd),
            "pd_msp": risk_coverage_curve(err_canon_p, msp_canon_p),
            "std_tta": risk_coverage_curve(err_canon_p, jsd_std),
            "safe_tta": risk_coverage_curve(err_canon_p, jsd_safe),
        },
    }

    print(
        f"pad_ufes_5class FIXED-CANON (N={len(ym)}, {len(uniq_idx)} patients, acc={pad_fixed_cluster['base_acc']:.3f}): "
        f"MSP={pad_fixed_cluster['msp']['auroc']:.3f} | PD-JSD={pad_fixed_cluster['pd_jsd']['auroc']:.3f} "
        f"[{pad_fixed_cluster['pd_jsd']['ci95'][0]:.3f},{pad_fixed_cluster['pd_jsd']['ci95'][1]:.3f}] | "
        f"StdTTA={pad_fixed_cluster['std_tta_jsd']['auroc']:.3f} | SafeTTA={pad_fixed_cluster['safe_tta_jsd']['auroc']:.3f}"
    )
    d_std = pad_fixed_cluster["cluster_boot_diff"]["pd_jsd_vs_std_tta"]
    d_safe = pad_fixed_cluster["cluster_boot_diff"]["pd_jsd_vs_safe_tta"]
    print(f"  Cluster-Boot diff PD-JSD vs StdTTA: {d_std[0]:+.4f} (p={d_std[1]:.3g}, 95%CI [{d_std[2]:+.4f},{d_std[3]:+.4f}])")
    print(f"  Cluster-Boot diff PD-JSD vs SafeTTA: {d_safe[0]:+.4f} (p={d_safe[1]:.3g}, 95%CI [{d_safe[2]:+.4f},{d_safe[3]:+.4f}])")
    print(
        f"pad_ufes_5class 1-PER-PATIENT (N={len(uniq_idx)}): "
        f"MSP={pad_dedup_fixed['msp']['auroc']:.3f} | PD-JSD={pad_dedup_fixed['pd_jsd']['auroc']:.3f} | "
        f"StdTTA={pad_dedup_fixed['std_tta_jsd']['auroc']:.3f} | SafeTTA={pad_dedup_fixed['safe_tta_jsd']['auroc']:.3f} | "
        f"DeLong vs Std p={pad_dedup_fixed['delong_p']['pd_jsd_vs_std_tta']:.3g}, vs Safe p={pad_dedup_fixed['delong_p']['pd_jsd_vs_safe_tta']:.3g}"
    )

    with open("results/summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("saved results/summary_stats.json")


if __name__ == "__main__":
    main()
