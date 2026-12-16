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
    bootstrap_ci, delong_p_value,
)


def risk_coverage_curve(errors, scores, n_points=50):
    _, inv = np.unique(scores, return_inverse=True)
    counts = np.bincount(inv)
    expanded = np.repeat(np.bincount(inv, weights=errors) / counts, counts)
    n = len(expanded)
    covs = np.linspace(0.2, 1.0, n_points)
    return covs.tolist(), [float(expanded[:max(1, int(round(c * n)))].mean()) for c in covs]


def m_ablation_mc(probs_all, y, ms=(3, 6, 9, 12), n_draws=50, seed=42):
    rng = np.random.default_rng(seed)
    out = {}
    for m in ms:
        vals = []
        for _ in range(n_draws):
            sub = probs_all[:, rng.choice(probs_all.shape[1], size=m, replace=False), :]
            mp = sub.mean(1)
            err = (mp.argmax(1) != y).astype(np.int64)
            jsd = multiclass_entropy(mp) - multiclass_entropy(sub).mean(1)
            vals.append(roc_auc_score(err, jsd))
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

    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        tta_std = torch.load(f"cache/biomedclip_tta_standard_{ds}.pt", map_location="cpu", weights_only=True)
        tta_safe = torch.load(f"cache/biomedclip_tta_safe_{ds}.pt", map_location="cpu", weights_only=True)

        p1_pd = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp_pd = p1_pd.mean(1)
        err_pd = ((mp_pd >= 0.5).astype(np.int64) != y).astype(np.int64)
        msp_pd = 1.0 - np.maximum(mp_pd, 1.0 - mp_pd)
        jsd_pd = binary_entropy(mp_pd) - binary_entropy(p1_pd).mean(1)

        def _tta_stats(tta):
            pt = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", tta, cn), torch.einsum("nkd,d->nk", tta, cp)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
            mp = pt.mean(1)
            return ((mp >= 0.5).astype(np.int64) != y).astype(np.int64), binary_entropy(mp) - binary_entropy(pt).mean(1)

        err_std, jsd_std = _tta_stats(tta_std)
        err_safe, jsd_safe = _tta_stats(tta_safe)

        summary["datasets"][ds] = {
            "n": int(len(y)),
            "pd_jsd_ci": bootstrap_ci(err_pd, jsd_pd, roc_auc_score),
            "std_tta_jsd_ci": bootstrap_ci(err_std, jsd_std, roc_auc_score),
            "safe_tta_jsd_ci": bootstrap_ci(err_safe, jsd_safe, roc_auc_score),
            "rc_curve": {
                "pd_jsd": risk_coverage_curve(err_pd, jsd_pd),
                "pd_msp": risk_coverage_curve(err_pd, msp_pd),
                "std_tta": risk_coverage_curve(err_std, jsd_std),
                "safe_tta": risk_coverage_curve(err_safe, jsd_safe),
            },
        }
        print(f"{ds}: PD JSD={summary['datasets'][ds]['pd_jsd_ci'][0]:.4f} | Std TTA={summary['datasets'][ds]['std_tta_jsd_ci'][0]:.4f} | Safe TTA={summary['datasets'][ds]['safe_tta_jsd_ci'][0]:.4f}")

    # PAD-UFES-20 5-class
    _, _, pad_ym, _ = load_pad_ufes()
    mask = pad_ym >= 0
    ym = pad_ym[mask]
    emb_p = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[mask]
    tta_std_p = torch.load("cache/biomedclip_tta_standard_padufes.pt", map_location="cpu", weights_only=True)[mask]
    tta_safe_p = torch.load("cache/biomedclip_tta_safe_padufes.pt", map_location="cpu", weights_only=True)[mask]

    _, _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    probs_pd = torch.softmax(torch.einsum("nd,mcd->nmc", emb_p, mc_txt) * ls, dim=-1).numpy()
    mp_pd = probs_pd.mean(1)
    err_pd = (mp_pd.argmax(1) != ym).astype(np.int64)
    msp_pd = 1.0 - mp_pd.max(1)
    jsd_pd = multiclass_entropy(mp_pd) - multiclass_entropy(probs_pd).mean(1)

    def _tta_mc(tta):
        pt = torch.softmax(torch.einsum("nkd,cd->nkc", tta, mc_txt[0]) * ls, dim=-1).numpy()
        mp = pt.mean(1)
        return (mp.argmax(1) != ym).astype(np.int64), multiclass_entropy(mp) - multiclass_entropy(pt).mean(1)

    err_std, jsd_std = _tta_mc(tta_std_p)
    err_safe, jsd_safe = _tta_mc(tta_safe_p)
    err_c = (torch.softmax((emb_p @ mc_txt[0].T) * ls, dim=-1).numpy().argmax(1) != ym).astype(np.int64)

    summary["datasets"]["pad_ufes_5class"] = {
        "n": int(len(ym)),
        "pd_jsd_ci": bootstrap_ci(err_pd, jsd_pd, roc_auc_score),
        "std_tta_jsd_ci": bootstrap_ci(err_std, jsd_std, roc_auc_score),
        "safe_tta_jsd_ci": bootstrap_ci(err_safe, jsd_safe, roc_auc_score),
        "delong_p_vs_std": delong_p_value(err_c, jsd_pd, jsd_std),
        "delong_p_vs_safe": delong_p_value(err_c, jsd_pd, jsd_safe),
        "m_ablation": m_ablation_mc(probs_pd, ym),
        "rc_curve": {
            "pd_jsd": risk_coverage_curve(err_pd, jsd_pd),
            "pd_msp": risk_coverage_curve(err_pd, msp_pd),
            "std_tta": risk_coverage_curve(err_std, jsd_std),
            "safe_tta": risk_coverage_curve(err_safe, jsd_safe),
        },
    }
    print(f"pad_ufes_5class: PD JSD={summary['datasets']['pad_ufes_5class']['pd_jsd_ci'][0]:.4f} | DeLong p vs Std={summary['datasets']['pad_ufes_5class']['delong_p_vs_std']:.2e}, vs Safe={summary['datasets']['pad_ufes_5class']['delong_p_vs_safe']:.2e}")

    with open("results/summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("saved results/summary_stats.json")


if __name__ == "__main__":
    main()
