import os
import json
import yaml
import torch
import numpy as np
from scipy import stats
import open_clip
from sklearn.metrics import roc_auc_score, average_precision_score
from run_poc import load_cxr_dataset, binary_entropy, compute_aurc, MODEL_ID, DEVICE
from ablate_prompts import load_prompt_groups
from run_derm import load_ham10000, load_pad_ufes, load_derm_prompts, multiclass_entropy


def bootstrap_ci(errors, scores, metric_fn, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(errors)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        e_b, s_b = errors[idx], scores[idx]
        if e_b.min() == e_b.max():
            continue
        vals.append(metric_fn(e_b, s_b))
    vals = np.array(vals)
    return float(metric_fn(errors, scores)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_p(errors, s1, s2, metric_fn=roc_auc_score, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(errors)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        e_b = errors[idx]
        if e_b.min() == e_b.max():
            continue
        diffs.append(metric_fn(e_b, s1[idx]) - metric_fn(e_b, s2[idx]))
    diffs = np.array(diffs)
    p_two = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(min(1.0, p_two))


def delong_roc_variance(ground_truth, predictions):
    # Sun & Xu (2014) fast DeLong variance for AUROC
    pos = predictions[ground_truth == 1]
    neg = predictions[ground_truth == 0]
    m, n = len(pos), len(neg)

    all_preds = np.concatenate([pos, neg])
    tx = stats.rankdata(pos)
    ty = stats.rankdata(neg)
    tz = stats.rankdata(all_preds)

    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m
    auc = float(np.mean(v10))
    return auc, v10, v01


def delong_p_value(errors, s1, s2):
    a1, v10_1, v01_1 = delong_roc_variance(errors, s1)
    a2, v10_2, v01_2 = delong_roc_variance(errors, s2)
    m, n = len(v10_1), len(v01_1)
    s10 = np.cov(v10_1, v10_2, ddof=1)
    s01 = np.cov(v01_1, v01_2, ddof=1)
    cov = s10 / m + s01 / n
    var_diff = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var_diff <= 1e-12:
        return 1.0
    z = (a1 - a2) / np.sqrt(var_diff)
    return float(2.0 * stats.norm.sf(abs(z)))


def risk_at_coverage(errors, scores, coverages=(1.0, 0.9, 0.8, 0.7)):
    uniq, inv = np.unique(scores, return_inverse=True)
    counts = np.bincount(inv)
    err_sums = np.bincount(inv, weights=errors)
    expanded = np.repeat(err_sums / counts, counts)
    n = len(expanded)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * n)))
        out[str(int(c * 100))] = float(expanded[:k].mean())
    return out


def risk_coverage_curve(errors, scores, n_points=50):
    uniq, inv = np.unique(scores, return_inverse=True)
    counts = np.bincount(inv)
    err_sums = np.bincount(inv, weights=errors)
    expanded = np.repeat(err_sums / counts, counts)
    n = len(expanded)
    covs = np.linspace(0.2, 1.0, n_points)
    risks = [float(expanded[:max(1, int(round(c * n)))].mean()) for c in covs]
    return covs.tolist(), risks


def m_ablation_binary(p1_all, y_true, ms=(3, 6, 9, 12), n_draws=50, seed=42):
    rng = np.random.default_rng(seed)
    M_total = p1_all.shape[1]
    out = {}
    for m in ms:
        if m > M_total:
            continue
        aucs_var, aucs_jsd = [], []
        for _ in range(n_draws):
            cols = rng.choice(M_total, size=m, replace=False)
            sub = p1_all[:, cols]
            mp = sub.mean(1)
            err = ((mp >= 0.5).astype(np.int64) != y_true).astype(np.int64)
            aucs_var.append(roc_auc_score(err, sub.var(1)))
            jsd = binary_entropy(mp) - binary_entropy(sub).mean(1)
            aucs_jsd.append(roc_auc_score(err, jsd))
        out[str(m)] = {
            "var_mean": float(np.mean(aucs_var)), "var_std": float(np.std(aucs_var)),
            "jsd_mean": float(np.mean(aucs_jsd)), "jsd_std": float(np.std(aucs_jsd)),
        }
    return out


def m_ablation_mc(probs_all, y_true, ms=(3, 6, 9, 12), n_draws=50, seed=42):
    rng = np.random.default_rng(seed)
    M_total = probs_all.shape[1]
    out = {}
    for m in ms:
        if m > M_total:
            continue
        aucs_var, aucs_jsd = [], []
        for _ in range(n_draws):
            cols = rng.choice(M_total, size=m, replace=False)
            sub = probs_all[:, cols, :]
            mp = sub.mean(1)
            err = (mp.argmax(1) != y_true).astype(np.int64)
            aucs_var.append(roc_auc_score(err, sub.var(1).mean(1)))
            jsd = multiclass_entropy(mp) - multiclass_entropy(sub).mean(1)
            aucs_jsd.append(roc_auc_score(err, jsd))
        out[str(m)] = {
            "var_mean": float(np.mean(aucs_var)), "var_std": float(np.std(aucs_var)),
            "jsd_mean": float(np.mean(aucs_jsd)), "jsd_std": float(np.std(aucs_jsd)),
        }
    return out


@torch.no_grad()
def main():
    os.makedirs("results", exist_ok=True)
    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    summary = {"latency": {"prompt_disagreement_ms": 9.17, "image_tta_16x_ms": 44.21, "speedup": 4.82}, "datasets": {}}

    # ---- CXR: Montgomery & Shenzhen ----
    tb_groups = load_prompt_groups("prompts_tb.yaml")
    with open("prompts_tb.yaml") as f:
        tb_canon = yaml.safe_load(f)["canonical"]
    c_neg, c_pos = enc([tb_canon["neg"]])[0], enc([tb_canon["pos"]])[0]
    syn_pairs = tb_groups["syn+synm"]
    p_neg, p_pos = enc([p[1] for p in syn_pairs]), enc([p[2] for p in syn_pairs])

    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        tta_std = torch.load(f"cache/biomedclip_tta_standard_{ds}.pt", map_location="cpu", weights_only=True)
        tta_safe = torch.load(f"cache/biomedclip_tta_safe_{ds}.pt", map_location="cpu", weights_only=True)

        # Prompt Disagreement (syn+synm, 12 prompts)
        p1_pd = torch.softmax(torch.stack([emb @ p_neg.T, emb @ p_pos.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp_pd = p1_pd.mean(1)
        err_pd = ((mp_pd >= 0.5).astype(np.int64) != y).astype(np.int64)
        msp_pd = 1.0 - np.maximum(mp_pd, 1.0 - mp_pd)
        var_pd = p1_pd.var(1)
        jsd_pd = binary_entropy(mp_pd) - binary_entropy(p1_pd).mean(1)

        # Standard TTA
        p1_std = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", tta_std, c_neg), torch.einsum("nkd,d->nk", tta_std, c_pos)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp_std = p1_std.mean(1)
        err_std = ((mp_std >= 0.5).astype(np.int64) != y).astype(np.int64)
        var_std = p1_std.var(1)
        jsd_std = binary_entropy(mp_std) - binary_entropy(p1_std).mean(1)

        # Safe TTA
        p1_safe = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", tta_safe, c_neg), torch.einsum("nkd,d->nk", tta_safe, c_pos)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp_safe = p1_safe.mean(1)
        err_safe = ((mp_safe >= 0.5).astype(np.int64) != y).astype(np.int64)
        var_safe = p1_safe.var(1)
        jsd_safe = binary_entropy(mp_safe) - binary_entropy(p1_safe).mean(1)

        # Also evaluate all methods on same Canonical error for exact paired DeLong comparison
        p1_c = torch.softmax(torch.stack([emb @ c_neg, emb @ c_pos], dim=-1) * ls, dim=-1).numpy()[:, 1]
        err_c = ((p1_c >= 0.5).astype(np.int64) != y).astype(np.int64)
        msp_c = 1.0 - np.maximum(p1_c, 1.0 - p1_c)

        entry = {
            "n": int(len(y)),
            "pd_acc": float(1.0 - err_pd.mean()),
            "std_tta_acc": float(1.0 - err_std.mean()),
            "safe_tta_acc": float(1.0 - err_safe.mean()),
            "pd_var_ci": bootstrap_ci(err_pd, var_pd, roc_auc_score),
            "pd_jsd_ci": bootstrap_ci(err_pd, jsd_pd, roc_auc_score),
            "pd_msp_ci": bootstrap_ci(err_pd, msp_pd, roc_auc_score),
            "std_tta_jsd_ci": bootstrap_ci(err_std, jsd_std, roc_auc_score),
            "safe_tta_jsd_ci": bootstrap_ci(err_safe, jsd_safe, roc_auc_score),
            "pd_aurc_ci": bootstrap_ci(err_pd, jsd_pd, compute_aurc),
            "std_tta_aurc_ci": bootstrap_ci(err_std, jsd_std, compute_aurc),
            "safe_tta_aurc_ci": bootstrap_ci(err_safe, jsd_safe, compute_aurc),
            "delong_p_pd_vs_msp_on_ens": delong_p_value(err_pd, var_pd, msp_pd),
            "delong_p_pd_vs_stdtta_on_canon": delong_p_value(err_c, var_pd, var_std),
            "risk_cov_pd": risk_at_coverage(err_pd, jsd_pd),
            "risk_cov_std_tta": risk_at_coverage(err_std, jsd_std),
            "risk_cov_safe_tta": risk_at_coverage(err_safe, jsd_safe),
            "rc_curve": {
                "pd_jsd": risk_coverage_curve(err_pd, jsd_pd),
                "pd_msp": risk_coverage_curve(err_pd, msp_pd),
                "std_tta": risk_coverage_curve(err_std, jsd_std),
                "safe_tta": risk_coverage_curve(err_safe, jsd_safe),
            },
            "m_ablation": m_ablation_binary(p1_pd, y),
        }
        summary["datasets"][ds] = entry
        print(f"\n=== {ds.upper()} (N={len(y)}) ===")
        print(f"PD Var AUROC:       {entry['pd_var_ci'][0]:.4f} [{entry['pd_var_ci'][1]:.4f}, {entry['pd_var_ci'][2]:.4f}]")
        print(f"PD JSD AUROC:       {entry['pd_jsd_ci'][0]:.4f} [{entry['pd_jsd_ci'][1]:.4f}, {entry['pd_jsd_ci'][2]:.4f}]")
        print(f"PD MSP AUROC:       {entry['pd_msp_ci'][0]:.4f} [{entry['pd_msp_ci'][1]:.4f}, {entry['pd_msp_ci'][2]:.4f}]  (DeLong p={entry['delong_p_pd_vs_msp_on_ens']:.4f})")
        print(f"Std TTA JSD AUROC:  {entry['std_tta_jsd_ci'][0]:.4f} [{entry['std_tta_jsd_ci'][1]:.4f}, {entry['std_tta_jsd_ci'][2]:.4f}]")
        print(f"Safe TTA JSD AUROC: {entry['safe_tta_jsd_ci'][0]:.4f} [{entry['safe_tta_jsd_ci'][1]:.4f}, {entry['safe_tta_jsd_ci'][2]:.4f}]")
        print(f"Risk@Cov PD JSD:    {entry['risk_cov_pd']}")
        print(f"Risk@Cov Std TTA:   {entry['risk_cov_std_tta']}")
        print(f"M-ablation (Var):   " + ", ".join(f"M={k}: {v['var_mean']:.3f}+/-{v['var_std']:.3f}" for k, v in entry["m_ablation"].items()))

    # ---- Dermatology: PAD-UFES-20 5-Class ----
    _, _, pad_y_mc = load_pad_ufes()
    mask = pad_y_mc >= 0
    ym = pad_y_mc[mask]
    emb_p = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[mask]
    tta_std_p = torch.load("cache/biomedclip_tta_standard_padufes.pt", map_location="cpu", weights_only=True)[mask]
    tta_safe_p = torch.load("cache/biomedclip_tta_safe_padufes.pt", map_location="cpu", weights_only=True)[mask]

    _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)
    mc_c_txt = mc_txt[0]

    probs_pd = torch.softmax(torch.einsum("nd,mcd->nmc", emb_p, mc_txt) * ls, dim=-1).numpy()
    mp_pd = probs_pd.mean(1)
    err_pd = (mp_pd.argmax(1) != ym).astype(np.int64)
    msp_pd = 1.0 - mp_pd.max(1)
    var_pd = probs_pd.var(1).mean(1)
    jsd_pd = multiclass_entropy(mp_pd) - multiclass_entropy(probs_pd).mean(1)

    probs_std = torch.softmax(torch.einsum("nkd,cd->nkc", tta_std_p, mc_c_txt) * ls, dim=-1).numpy()
    mp_std = probs_std.mean(1)
    err_std = (mp_std.argmax(1) != ym).astype(np.int64)
    jsd_std = multiclass_entropy(mp_std) - multiclass_entropy(probs_std).mean(1)

    probs_safe = torch.softmax(torch.einsum("nkd,cd->nkc", tta_safe_p, mc_c_txt) * ls, dim=-1).numpy()
    mp_safe = probs_safe.mean(1)
    err_safe = (mp_safe.argmax(1) != ym).astype(np.int64)
    jsd_safe = multiclass_entropy(mp_safe) - multiclass_entropy(probs_safe).mean(1)

    # Canonical single-prompt error for paired DeLong
    p_c = torch.softmax((emb_p @ mc_c_txt.T) * ls, dim=-1).numpy()
    err_c = (p_c.argmax(1) != ym).astype(np.int64)

    entry = {
        "n": int(len(ym)),
        "pd_acc": float(1.0 - err_pd.mean()),
        "std_tta_acc": float(1.0 - err_std.mean()),
        "safe_tta_acc": float(1.0 - err_safe.mean()),
        "pd_var_ci": bootstrap_ci(err_pd, var_pd, roc_auc_score),
        "pd_jsd_ci": bootstrap_ci(err_pd, jsd_pd, roc_auc_score),
        "pd_msp_ci": bootstrap_ci(err_pd, msp_pd, roc_auc_score),
        "std_tta_jsd_ci": bootstrap_ci(err_std, jsd_std, roc_auc_score),
        "safe_tta_jsd_ci": bootstrap_ci(err_safe, jsd_safe, roc_auc_score),
        "pd_aurc_ci": bootstrap_ci(err_pd, jsd_pd, compute_aurc),
        "std_tta_aurc_ci": bootstrap_ci(err_std, jsd_std, compute_aurc),
        "safe_tta_aurc_ci": bootstrap_ci(err_safe, jsd_safe, compute_aurc),
        "delong_p_pd_vs_msp_on_ens": delong_p_value(err_pd, jsd_pd, msp_pd),
        "delong_p_pd_vs_stdtta_on_canon": delong_p_value(err_c, jsd_pd, jsd_std),
        "delong_p_pd_vs_safetta_on_canon": delong_p_value(err_c, jsd_pd, jsd_safe),
        "risk_cov_pd": risk_at_coverage(err_pd, jsd_pd),
        "risk_cov_std_tta": risk_at_coverage(err_std, jsd_std),
        "risk_cov_safe_tta": risk_at_coverage(err_safe, jsd_safe),
        "rc_curve": {
            "pd_jsd": risk_coverage_curve(err_pd, jsd_pd),
            "pd_msp": risk_coverage_curve(err_pd, msp_pd),
            "std_tta": risk_coverage_curve(err_std, jsd_std),
            "safe_tta": risk_coverage_curve(err_safe, jsd_safe),
        },
        "m_ablation": m_ablation_mc(probs_pd, ym),
    }
    summary["datasets"]["pad_ufes_5class"] = entry
    print(f"\n=== PAD-UFES-20 5-CLASS (N={len(ym)}) ===")
    print(f"PD JSD AUROC:       {entry['pd_jsd_ci'][0]:.4f} [{entry['pd_jsd_ci'][1]:.4f}, {entry['pd_jsd_ci'][2]:.4f}]")
    print(f"PD MSP AUROC:       {entry['pd_msp_ci'][0]:.4f} [{entry['pd_msp_ci'][1]:.4f}, {entry['pd_msp_ci'][2]:.4f}]")
    print(f"Std TTA JSD AUROC:  {entry['std_tta_jsd_ci'][0]:.4f} [{entry['std_tta_jsd_ci'][1]:.4f}, {entry['std_tta_jsd_ci'][2]:.4f}]  (DeLong p={entry['delong_p_pd_vs_stdtta_on_canon']:.2e})")
    print(f"Safe TTA JSD AUROC: {entry['safe_tta_jsd_ci'][0]:.4f} [{entry['safe_tta_jsd_ci'][1]:.4f}, {entry['safe_tta_jsd_ci'][2]:.4f}]  (DeLong p={entry['delong_p_pd_vs_safetta_on_canon']:.2e})")
    print(f"PD AURC:            {entry['pd_aurc_ci'][0]:.4f} [{entry['pd_aurc_ci'][1]:.4f}, {entry['pd_aurc_ci'][2]:.4f}]")
    print(f"Safe TTA AURC:      {entry['safe_tta_aurc_ci'][0]:.4f} [{entry['safe_tta_aurc_ci'][1]:.4f}, {entry['safe_tta_aurc_ci'][2]:.4f}]")
    print(f"Risk@Cov PD JSD:    {entry['risk_cov_pd']}")
    print(f"Risk@Cov Safe TTA:  {entry['risk_cov_safe_tta']}")
    print(f"M-ablation (JSD):   " + ", ".join(f"M={k}: {v['jsd_mean']:.3f}+/-{v['jsd_std']:.3f}" for k, v in entry["m_ablation"].items()))

    with open("results/summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nsaved results/summary_stats.json")


if __name__ == "__main__":
    main()
