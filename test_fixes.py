import os
import yaml
import torch
import numpy as np
from scipy.stats import rankdata
import open_clip
from sklearn.metrics import roc_auc_score
from run_poc import load_cxr_dataset, binary_entropy, compute_aurc, MODEL_ID, DEVICE
from ablate_prompts import load_prompt_groups
from run_derm import load_ham10000, load_pad_ufes, load_derm_prompts, multiclass_entropy


def cc_zscore(scores, preds):
    out = np.zeros_like(scores, dtype=np.float64)
    for c in np.unique(preds):
        m = preds == c
        if m.sum() > 1:
            s = scores[m]
            out[m] = (s - s.mean()) / (s.std() + 1e-8)
    return out


def cc_percentile(scores, preds):
    out = np.zeros_like(scores, dtype=np.float64)
    for c in np.unique(preds):
        m = preds == c
        if m.sum() > 1:
            out[m] = rankdata(scores[m]) / m.sum()
    return out


def znorm(x):
    return (x - x.mean()) / (x.std() + 1e-8)


@torch.no_grad()
def main():
    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    print("=== PART A: CLASS-CONDITIONED NORMALIZATION (LABEL-FREE) ===")
    print(f"{'Dataset':<22} | {'Raw Var':>8} {'CC-Z Var':>8} {'CC-Pct':>8} | {'Raw JSD':>8} {'CC-Z JSD':>8} | {'AURC Raw':>8} {'AURC CC':>8}")

    # 1. CXR: Montgomery & Shenzhen (syn+synm)
    tb_syn = load_prompt_groups("prompts_tb.yaml")["syn+synm"]
    tbn, tbp = enc([p[1] for p in tb_syn]), enc([p[2] for p in tb_syn])
    cxr_cache = {}
    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        p1 = torch.softmax(torch.stack([emb @ tbn.T, emb @ tbp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != y).astype(np.int64)
        var = p1.var(1)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        cxr_cache[ds] = (y, err, var, jsd)

        vz, vp = cc_zscore(var, pred), cc_percentile(var, pred)
        jz = cc_zscore(jsd, pred)
        print(f"{ds:<22} | {roc_auc_score(err, var):>8.4f} {roc_auc_score(err, vz):>8.4f} {roc_auc_score(err, vp):>8.4f} | {roc_auc_score(err, jsd):>8.4f} {roc_auc_score(err, jz):>8.4f} | {compute_aurc(err, jsd):>8.4f} {compute_aurc(err, jz):>8.4f}")

    # 2. HAM10000 (syntactic & syn+synm)
    _, ham_y = load_ham10000()
    ham_emb = torch.load("cache/biomedclip_ham10000.pt", map_location="cpu", weights_only=True)
    bin_groups, mc_groups = load_derm_prompts()
    for gname in ["syntactic", "syn+synm"]:
        pairs = bin_groups[gname]
        pn, pp = enc([x[0] for x in pairs]), enc([x[1] for x in pairs])
        p1 = torch.softmax(torch.stack([ham_emb @ pn.T, ham_emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != ham_y).astype(np.int64)
        var = p1.var(1)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        vz, vp = cc_zscore(var, pred), cc_percentile(var, pred)
        jz = cc_zscore(jsd, pred)
        print(f"{'ham10000_' + gname:<22} | {roc_auc_score(err, var):>8.4f} {roc_auc_score(err, vz):>8.4f} {roc_auc_score(err, vp):>8.4f} | {roc_auc_score(err, jsd):>8.4f} {roc_auc_score(err, jz):>8.4f} | {compute_aurc(err, jsd):>8.4f} {compute_aurc(err, jz):>8.4f}")

    # 3. PAD-UFES-20 Binary & 5-Class
    _, pad_y_bin, pad_y_mc = load_pad_ufes()
    pad_emb = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)
    pairs = bin_groups["syntactic"]
    pn, pp = enc([x[0] for x in pairs]), enc([x[1] for x in pairs])
    p1 = torch.softmax(torch.stack([pad_emb @ pn.T, pad_emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    mp = p1.mean(1)
    pred = (mp >= 0.5).astype(np.int64)
    err = (pred != pad_y_bin).astype(np.int64)
    var = p1.var(1)
    jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
    vz, vp = cc_zscore(var, pred), cc_percentile(var, pred)
    jz = cc_zscore(jsd, pred)
    print(f"{'pad_ufes_binary':<22} | {roc_auc_score(err, var):>8.4f} {roc_auc_score(err, vz):>8.4f} {roc_auc_score(err, vp):>8.4f} | {roc_auc_score(err, jsd):>8.4f} {roc_auc_score(err, jz):>8.4f} | {compute_aurc(err, jsd):>8.4f} {compute_aurc(err, jz):>8.4f}")

    valid = pad_y_mc >= 0
    ym = pad_y_mc[valid]
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)
    probs = torch.softmax(torch.einsum("nd,mcd->nmc", pad_emb[valid], mc_txt) * ls, dim=-1).numpy()
    mp = probs.mean(1)
    pred = mp.argmax(1)
    err = (pred != ym).astype(np.int64)
    var = probs.var(1).mean(1)
    jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
    vz, vp = cc_zscore(var, pred), cc_percentile(var, pred)
    jz = cc_zscore(jsd, pred)
    print(f"{'pad_ufes_5class':<22} | {roc_auc_score(err, var):>8.4f} {roc_auc_score(err, vz):>8.4f} {roc_auc_score(err, vp):>8.4f} | {roc_auc_score(err, jsd):>8.4f} {roc_auc_score(err, jz):>8.4f} | {compute_aurc(err, jsd):>8.4f} {compute_aurc(err, jz):>8.4f}")

    # ==========================================================
    # PART B: CHEAP HYBRID (PROMPT DISAGREEMENT + K_small SAFE TTA)
    # ==========================================================
    print("\n=== PART B: CHEAP HYBRID (PROMPT DISAGREEMENT + 2x/4x SAFE TTA) ===")
    with open("prompts_tb.yaml") as f:
        tb_c = yaml.safe_load(f)["canonical"]
    cn, cp = enc([tb_c["neg"]])[0], enc([tb_c["pos"]])[0]

    for ds in ["montgomery", "shenzhen"]:
        y, err_pd, var_pd, jsd_pd = cxr_cache[ds]
        tta_safe = torch.load(f"cache/biomedclip_tta_safe_{ds}.pt", map_location="cpu", weights_only=True)
        print(f"\n[{ds.upper()}] PD-only JSD: {roc_auc_score(err_pd, jsd_pd):.4f} (AURC {compute_aurc(err_pd, jsd_pd):.4f})")
        for k in [2, 4, 8, 16]:
            sub = tta_safe[:, :k, :]
            p1_t = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", sub, cn), torch.einsum("nkd,d->nk", sub, cp)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
            jsd_t = binary_entropy(p1_t.mean(1)) - binary_entropy(p1_t).mean(1)
            hyb = 0.5 * znorm(jsd_pd) + 0.5 * znorm(jsd_t)
            print(f"  K={k:2d} Safe TTA -> TTA-only JSD: {roc_auc_score(err_pd, jsd_t):.4f} | PD+TTA Hybrid: {roc_auc_score(err_pd, hyb):.4f} (AURC {compute_aurc(err_pd, hyb):.4f})")

    # PAD-UFES-20 5-class cheap hybrid
    tta_safe_p = torch.load("cache/biomedclip_tta_safe_padufes.pt", map_location="cpu", weights_only=True)[valid]
    print(f"\n[PAD-UFES-20 5-CLASS] PD-only JSD: {roc_auc_score(err, jsd):.4f} (AURC {compute_aurc(err, jsd):.4f})")
    for k in [2, 4, 8, 16]:
        sub = tta_safe_p[:, :k, :]
        pt = torch.softmax(torch.einsum("nkd,cd->nkc", sub, mc_txt[0]) * ls, dim=-1).numpy()
        jsd_t = multiclass_entropy(pt.mean(1)) - multiclass_entropy(pt).mean(1)
        hyb = 0.5 * znorm(jsd) + 0.5 * znorm(jsd_t)
        print(f"  K={k:2d} Safe TTA -> TTA-only JSD: {roc_auc_score(err, jsd_t):.4f} | PD+TTA Hybrid: {roc_auc_score(err, hyb):.4f} (AURC {compute_aurc(err, hyb):.4f})")


if __name__ == "__main__":
    main()
