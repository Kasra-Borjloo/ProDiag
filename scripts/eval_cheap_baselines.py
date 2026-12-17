import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
import open_clip
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_ham5, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc,
    cc_zscore, delong_p_value, cluster_bootstrap_diff_p,
)


def norm_rank(x):
    return rankdata(x) / len(x)


def eval_row(err, score):
    return {
        "auroc": float(roc_auc_score(err, score)),
        "aurc": compute_aurc(err, score),
        "eaurc": compute_eaurc(err, score),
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

    out = {}

    # 1. CXR (Montgomery & Shenzhen)
    tb_canon, tb_groups = load_tb_prompts()
    cn, cp = enc([tb_canon["neg"]])[0], enc([tb_canon["pos"]])[0]
    syn = tb_groups["syn+synm"]
    pn, pp = enc([p[0] for p in syn]), enc([p[1] for p in syn])

    print("=== CHEAP BASELINES: MCM (tau=1), Temp-MSP, Rank-Avg MSP+PD Hybrid & Spearman r ===")
    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)

        logits_c = torch.stack([emb @ cn, emb @ cp], dim=-1)  # raw cosine similarities
        p_c = torch.softmax(logits_c * ls, dim=-1).numpy()[:, 1]
        pred_c = (p_c >= 0.5).astype(np.int64)
        err_c = (pred_c != y).astype(np.int64)
        msp_c = 1.0 - np.maximum(p_c, 1.0 - p_c)

        # MCM (Ming et al. 2022): softmax with tau=1.0 over raw cosine similarities
        p_mcm = torch.softmax(logits_c / 1.0, dim=-1).numpy()
        mcm_score = 1.0 - p_mcm.max(1)
        # Temp-scaled MSP (tau=0.05 -> scale=20)
        p_t05 = torch.softmax(logits_c * 20.0, dim=-1).numpy()
        msp_t05 = 1.0 - p_t05.max(1)

        p1_pd = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp_pd = p1_pd.mean(1)
        jsd_pd = binary_entropy(mp_pd) - binary_entropy(p1_pd).mean(1)
        cc_z = cc_zscore(jsd_pd, pred_c)

        hyb_raw = 0.5 * norm_rank(msp_c) + 0.5 * norm_rank(jsd_pd)
        hyb_cc = 0.5 * norm_rank(msp_c) + 0.5 * norm_rank(cc_z)
        rho_raw = float(spearmanr(msp_c, jsd_pd).statistic)
        rho_cc = float(spearmanr(msp_c, cc_z).statistic)

        out[ds] = {
            "msp_native": eval_row(err_c, msp_c),
            "mcm_tau1": eval_row(err_c, mcm_score),
            "msp_tau005": eval_row(err_c, msp_t05),
            "pd_jsd": eval_row(err_c, jsd_pd),
            "cc_z_jsd": eval_row(err_c, cc_z),
            "hybrid_msp_jsd": eval_row(err_c, hyb_raw),
            "hybrid_msp_cc": eval_row(err_c, hyb_cc),
            "spearman_msp_jsd": rho_raw,
            "spearman_msp_cc": rho_cc,
            "delong_hyb_cc_vs_msp": delong_p_value(err_c, hyb_cc, msp_c),
        }
        print(
            f"  {ds:16s}: MSP={out[ds]['msp_native']['auroc']:.3f} | MCM(t=1)={out[ds]['mcm_tau1']['auroc']:.3f} | "
            f"PD-JSD={out[ds]['pd_jsd']['auroc']:.3f} | CC-Z={out[ds]['cc_z_jsd']['auroc']:.3f} | "
            f"Hyb(MSP+CC)={out[ds]['hybrid_msp_cc']['auroc']:.3f} (p vs MSP={out[ds]['delong_hyb_cc_vs_msp']:.3g}) | "
            f"Spearman(MSP,JSD)={rho_raw:.3f}"
        )

    # 2. 5-Class Dermatology (HAM10000 & PAD-UFES-20)
    _, _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    _, y_h5 = load_ham5()
    emb_h5 = torch.load("cache/biomedclip_ham5.pt", map_location="cpu", weights_only=True)

    _, _, pad_ym, df_pad = load_pad_ufes()
    mask_p = pad_ym >= 0
    y_p5 = pad_ym[mask_p]
    pids_p5 = df_pad["patient_id"].values[mask_p]
    emb_p5 = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[mask_p]

    for ds, emb_d, y_d, pids in [("ham10000_5class", emb_h5, y_h5, None), ("pad_ufes_5class", emb_p5, y_p5, pids_p5)]:
        logits_c = emb_d @ mc_txt[0].T
        p_c = torch.softmax(logits_c * ls, dim=-1).numpy()
        err_c = (p_c.argmax(1) != y_d).astype(np.int64)
        msp_c = 1.0 - p_c.max(1)
        mcm_score = 1.0 - torch.softmax(logits_c / 1.0, dim=-1).numpy().max(1)
        msp_t05 = 1.0 - torch.softmax(logits_c * 20.0, dim=-1).numpy().max(1)

        probs = torch.softmax(torch.einsum("nd,mcd->nmc", emb_d, mc_txt) * ls, dim=-1).numpy()
        mp_u = probs.mean(1)
        jsd_u = multiclass_entropy(mp_u) - multiclass_entropy(probs).mean(1)
        err_pd = (mp_u.argmax(1) != y_d).astype(np.int64)
        msp_pd = 1.0 - mp_u.max(1)

        hyb_canon = 0.5 * norm_rank(msp_c) + 0.5 * norm_rank(jsd_u)
        hyb_own = 0.5 * norm_rank(msp_pd) + 0.5 * norm_rank(jsd_u)
        rho = float(spearmanr(msp_c, jsd_u).statistic)

        entry = {
            "msp_native": eval_row(err_c, msp_c),
            "mcm_tau1": eval_row(err_c, mcm_score),
            "msp_tau005": eval_row(err_c, msp_t05),
            "pd_jsd": eval_row(err_c, jsd_u),
            "hybrid_msp_jsd_canon": eval_row(err_c, hyb_canon),
            "own_msp": eval_row(err_pd, msp_pd),
            "own_pd_jsd": eval_row(err_pd, jsd_u),
            "own_hybrid_msp_jsd": eval_row(err_pd, hyb_own),
            "spearman_msp_jsd": rho,
            "delong_hyb_vs_msp_canon": delong_p_value(err_c, hyb_canon, msp_c),
        }
        if pids is not None:
            entry["cluster_diff_hyb_vs_msp_canon"] = cluster_bootstrap_diff_p(err_c, hyb_canon, msp_c, pids, roc_auc_score)
            entry["cluster_diff_hyb_vs_msp_own"] = cluster_bootstrap_diff_p(err_pd, hyb_own, msp_pd, pids, roc_auc_score)
        out[ds] = entry
        print(
            f"  {ds:16s}: MSP={entry['msp_native']['auroc']:.3f} | MCM(t=1)={entry['mcm_tau1']['auroc']:.3f} | "
            f"MSP(t=.05)={entry['msp_tau005']['auroc']:.3f} | PD-JSD={entry['pd_jsd']['auroc']:.3f} | "
            f"Hyb(canon)={entry['hybrid_msp_jsd_canon']['auroc']:.3f} | "
            f"Own(MSP/JSD/Hyb)={entry['own_msp']['auroc']:.3f}/{entry['own_pd_jsd']['auroc']:.3f}/{entry['own_hybrid_msp_jsd']['auroc']:.3f} | "
            f"Spearman={rho:.3f}"
        )

    with open("results/cheap_baselines.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved results/cheap_baselines.json")


if __name__ == "__main__":
    main()
