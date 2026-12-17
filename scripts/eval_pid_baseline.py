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
    load_cxr_dataset, load_tb_prompts, load_ham5, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc, compute_fpr95,
    cc_zscore, shrinkage_cc, delong_p_value,
)


def zpe_weights_binary(p1_all, temp=1.0):
    """Unsupervised ZPE-style prompt quality weights (Morales-Garzon et al., 2026 / Allingham et al.):
    weights each prompt m by its mean predictive certainty & class balance on the unlabeled target set
    (downweighting degenerate/collapsed prompts like negation templates that predict one class on 100% of inputs).
    """
    # p1_all: [N, M]
    # 1) mean prompt entropy (lower = sharper)
    h_mean = binary_entropy(p1_all).mean(axis=0)  # [M]
    # 2) marginal class-prediction entropy across the batch (collapsed prompts have H(p_bar_m) ~ 0)
    p_bar_m = p1_all.mean(axis=0)  # [M]
    h_marg = binary_entropy(p_bar_m)  # [M]
    # Mutual information I(Y; X | prompt m) = H(mean_x p_m(y|x)) - mean_x H(p_m(y|x))
    mi_m = np.maximum(h_marg - h_mean, 0.0)
    logits = mi_m / max(temp, 1e-6)
    logits = logits - logits.max()
    w = np.exp(logits)
    return w / w.sum(), mi_m


def zpe_weights_multiclass(probs_all, temp=1.0):
    """Unsupervised ZPE-style prompt quality weights for multiclass [N, M, C]."""
    h_mean = multiclass_entropy(probs_all).mean(axis=0)  # [M]
    p_bar_m = probs_all.mean(axis=0)  # [M, C]
    h_marg = multiclass_entropy(p_bar_m)  # [M]
    mi_m = np.maximum(h_marg - h_mean, 0.0)
    logits = mi_m / max(temp, 1e-6)
    logits = logits - logits.max()
    w = np.exp(logits)
    return w / w.sum(), mi_m


def pid_weighted_jsd_binary(p1_all, w):
    w = w[None, :]
    mp = (p1_all * w).sum(axis=1)
    h_bar = binary_entropy(mp)
    mean_h = (binary_entropy(p1_all) * w).sum(axis=1)
    return np.maximum(h_bar - mean_h, 0.0), mp


def pid_weighted_jsd_mc(probs_all, w):
    w_col = w[None, :, None]
    mp = (probs_all * w_col).sum(axis=1)
    h_bar = multiclass_entropy(mp)
    mean_h = (multiclass_entropy(probs_all) * w[None, :]).sum(axis=1)
    return np.maximum(h_bar - mean_h, 0.0), mp


def summarize(err, score):
    return {
        "auroc": float(roc_auc_score(err, score)),
        "aurc": compute_aurc(err, score),
        "eaurc": compute_eaurc(err, score),
        "fpr95": compute_fpr95(err, score),
    }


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

    out = {"cxr": {}, "derm_5class": {}}

    # 1. CXR: compare Uniform PD-JSD vs ZPE-weighted PID-JSD (both on syn+synm AND on all including negation!)
    tb_canon, tb_groups = load_tb_prompts()
    cn, cp = enc([tb_canon["neg"]])[0], enc([tb_canon["pos"]])[0]

    print("=== PID (ZPE-Weighted Prompt Disagreement) vs Uniform PD vs CC-PD on CXR (Fixed Canonical Error) ===")
    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        p_c = torch.softmax(torch.stack([emb @ cn, emb @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
        pred_c = (p_c >= 0.5).astype(np.int64)
        err_c = (pred_c != y).astype(np.int64)
        msp_c = 1.0 - np.maximum(p_c, 1.0 - p_c)

        out["cxr"][ds] = {"msp": summarize(err_c, msp_c)}
        for pool in ["syn+synm", "all"]:
            pairs = tb_groups[pool]
            pn, pp = enc([p[0] for p in pairs]), enc([p[1] for p in pairs])
            p1 = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
            mp_u = p1.mean(1)
            jsd_u = binary_entropy(mp_u) - binary_entropy(p1).mean(1)
            w_zpe, mi_m = zpe_weights_binary(p1, temp=0.05)
            jsd_pid, _ = pid_weighted_jsd_binary(p1, w_zpe)
            cc_u = cc_zscore(jsd_u, pred_c)
            cc_pid = cc_zscore(jsd_pid, pred_c)

            out["cxr"][ds][pool] = {
                "uniform_jsd": summarize(err_c, jsd_u),
                "pid_zpe_jsd": summarize(err_c, jsd_pid),
                "cc_uniform_jsd": summarize(err_c, cc_u),
                "cc_pid_zpe_jsd": summarize(err_c, cc_pid),
                "delong_pid_vs_uniform": delong_p_value(err_c, jsd_pid, jsd_u),
                "delong_cc_uniform_vs_pid": delong_p_value(err_c, cc_u, jsd_pid),
                "zpe_weights_min_max": [float(w_zpe.min()), float(w_zpe.max())],
            }
            print(
                f"  {ds:10s} [{pool:8s}]: Uniform-JSD={roc_auc_score(err_c, jsd_u):.3f} | "
                f"PID(ZPE)-JSD={roc_auc_score(err_c, jsd_pid):.3f} (p={delong_p_value(err_c, jsd_pid, jsd_u):.3g}) | "
                f"CC-Uniform={roc_auc_score(err_c, cc_u):.3f} | CC-PID={roc_auc_score(err_c, cc_pid):.3f}"
            )

    # 2. 5-Class Dermatology (HAM10000 5-class & PAD-UFES-20 5-class)
    _, _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    print("\n=== PID (ZPE-Weighted) vs Uniform PD vs MSP on 5-Class Dermatology (Fixed Canonical Error) ===")
    _, y_h5 = load_ham5()
    emb_h5 = torch.load("cache/biomedclip_ham5.pt", map_location="cpu", weights_only=True)

    _, _, pad_ym, df_pad = load_pad_ufes()
    mask_p = pad_ym >= 0
    y_p5 = pad_ym[mask_p]
    emb_p5 = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[mask_p]

    for ds_name, emb_d, y_d in [("ham10000_5class", emb_h5, y_h5), ("pad_ufes_5class", emb_p5, y_p5)]:
        p_c = torch.softmax((emb_d @ mc_txt[0].T) * ls, dim=-1).numpy()
        pred_c = p_c.argmax(1)
        err_c = (pred_c != y_d).astype(np.int64)
        msp_c = 1.0 - p_c.max(1)

        probs = torch.softmax(torch.einsum("nd,mcd->nmc", emb_d, mc_txt) * ls, dim=-1).numpy()
        mp_u = probs.mean(1)
        jsd_u = multiclass_entropy(mp_u) - multiclass_entropy(probs).mean(1)
        w_zpe, _ = zpe_weights_multiclass(probs, temp=0.05)
        jsd_pid, _ = pid_weighted_jsd_mc(probs, w_zpe)
        cc_05 = shrinkage_cc(jsd_u, pred_c, 0.5)

        out["derm_5class"][ds_name] = {
            "n": int(len(y_d)),
            "canon_acc": float((err_c == 0).mean()),
            "msp": summarize(err_c, msp_c),
            "uniform_jsd": summarize(err_c, jsd_u),
            "pid_zpe_jsd": summarize(err_c, jsd_pid),
            "cc_lam05_jsd": summarize(err_c, cc_05),
            "delong_pid_vs_uniform": delong_p_value(err_c, jsd_pid, jsd_u),
        }
        print(
            f"  {ds_name:16s} (N={len(y_d)}, acc={float((err_c==0).mean()):.3f}): "
            f"MSP={roc_auc_score(err_c, msp_c):.3f} | Uniform-JSD={roc_auc_score(err_c, jsd_u):.3f} | "
            f"PID(ZPE)-JSD={roc_auc_score(err_c, jsd_pid):.3f} | CC(lam=0.5)={roc_auc_score(err_c, cc_05):.3f}"
        )

    with open("results/pid_baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved results/pid_baseline.json")


if __name__ == "__main__":
    main()
