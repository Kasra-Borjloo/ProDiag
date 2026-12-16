import os
import yaml
import torch
import numpy as np
import pandas as pd
import open_clip
from sklearn.metrics import roc_auc_score
from run_poc import load_cxr_dataset, binary_entropy, compute_aurc, MODEL_ID, DEVICE
from ablate_prompts import load_prompt_groups
from run_derm import load_ham10000, load_pad_ufes, load_derm_prompts, multiclass_entropy


@torch.no_grad()
def main():
    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls_default = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    # ==========================================================
    # 1. DIAGNOSE HAM10000 (WHY DID SYNTACTIC VAR DROP TO 0.43?)
    # ==========================================================
    print("=== 1. HAM10000 INVERSION DIAGNOSIS (BiomedCLIP) ===")
    _, ham_y = load_ham10000()
    ham_emb = torch.load("cache/biomedclip_ham10000.pt", map_location="cpu", weights_only=True)
    bin_groups, mc_groups = load_derm_prompts()
    syn = bin_groups["syntactic"]
    pn, pp = enc([x[0] for x in syn]), enc([x[1] for x in syn])
    logits = torch.stack([ham_emb @ pn.T, ham_emb @ pp.T], dim=-1) * ls_default
    p1 = torch.softmax(logits, dim=-1).numpy()[:, :, 1]
    mp = p1.mean(1)
    pred = (mp >= 0.5).astype(np.int64)
    err = (pred != ham_y).astype(np.int64)
    var = p1.var(1)

    tp = (pred == 1) & (ham_y == 1)
    tn = (pred == 0) & (ham_y == 0)
    fp = (pred == 1) & (ham_y == 0)
    fn = (pred == 0) & (ham_y == 1)
    print(f"Counts -> TP={tp.sum()}, TN={tn.sum()}, FP={fp.sum()}, FN={fn.sum()} (Total={len(ham_y)})")
    print(f"Mean Prompt Var -> TP: {var[tp].mean():.5f} | TN: {var[tn].mean():.5f} | FP: {var[fp].mean():.5f} | FN: {var[fn].mean():.5f}")
    print(f"Mean p(malig)   -> TP: {mp[tp].mean():.4f} | TN: {mp[tn].mean():.4f} | FP: {mp[fp].mean():.4f} | FN: {mp[fn].mean():.4f}")

    # Check AUROC separately within predicted-positive vs predicted-negative
    if (pred == 1).sum() > 0 and err[pred == 1].min() != err[pred == 1].max():
        print(f"Within pred=Malignant (TP vs FP, n={(pred==1).sum()}): Var AUROC = {roc_auc_score(err[pred==1], var[pred==1]):.4f}")
    if (pred == 0).sum() > 0 and err[pred == 0].min() != err[pred == 0].max():
        print(f"Within pred=Benign    (TN vs FN, n={(pred==0).sum()}): Var AUROC = {roc_auc_score(err[pred==0], var[pred==0]):.4f}")

    # Check balanced subset (all 1113 melanoma + 1113 random nevus)
    rng = np.random.default_rng(42)
    idx_pos = np.where(ham_y == 1)[0]
    idx_neg = rng.choice(np.where(ham_y == 0)[0], size=len(idx_pos), replace=False)
    idx_bal = np.concatenate([idx_pos, idx_neg])
    print(f"Balanced 50/50 HAM10000 (n={len(idx_bal)}): MSP AUROC = {roc_auc_score(err[idx_bal], 1-np.maximum(mp[idx_bal], 1-mp[idx_bal])):.4f}, Var AUROC = {roc_auc_score(err[idx_bal], var[idx_bal]):.4f}")

    # ==========================================================
    # 2. PATIENT-LEVEL CHECK ON PAD-UFES-20 (1 IMAGE PER PATIENT)
    # ==========================================================
    print("\n=== 2. PAD-UFES-20 PATIENT-LEVEL CHECK (NO DUPLICATE PATIENTS) ===")
    df = pd.read_csv("data/derm/pad_ufes_20/metadata.csv")
    _, _, pad_y_mc = load_pad_ufes()
    pad_emb = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    valid_idx = np.where(pad_y_mc >= 0)[0]
    df_valid = df.iloc[valid_idx].copy()
    df_valid["orig_idx"] = valid_idx
    first_per_patient = df_valid.drop_duplicates(subset=["patient_id"], keep="first")["orig_idx"].values

    probs_all = torch.softmax(torch.einsum("nd,mcd->nmc", pad_emb[first_per_patient], mc_txt) * ls_default, dim=-1).numpy()
    ym = pad_y_mc[first_per_patient]
    mp_p = probs_all.mean(1)
    err_p = (mp_p.argmax(1) != ym).astype(np.int64)
    msp_p = 1.0 - mp_p.max(1)
    jsd_p = multiclass_entropy(mp_p) - multiclass_entropy(probs_all).mean(1)

    tta_safe_p = torch.load("cache/biomedclip_tta_safe_padufes.pt", map_location="cpu", weights_only=True)[first_per_patient]
    probs_st = torch.softmax(torch.einsum("nkd,cd->nkc", tta_safe_p, mc_txt[0]) * ls_default, dim=-1).numpy()
    err_st = (probs_st.mean(1).argmax(1) != ym).astype(np.int64)
    jsd_st = multiclass_entropy(probs_st.mean(1)) - multiclass_entropy(probs_st).mean(1)
    print(f"Unique patients (N={len(ym)}): PD JSD AUROC={roc_auc_score(err_p, jsd_p):.4f} (AURC={compute_aurc(err_p, jsd_p):.4f}) | Safe TTA JSD AUROC={roc_auc_score(err_st, jsd_st):.4f} (AURC={compute_aurc(err_st, jsd_st):.4f})")

    # ==========================================================
    # 3. TEMPERATURE SWEEP & HYBRID (MSP + PROMPT DISAGREEMENT)
    # ==========================================================
    print("\n=== 3. TEMPERATURE SWEEP & HYBRID SCORES (BiomedCLIP) ===")
    tb_groups = load_prompt_groups("prompts_tb.yaml")
    tb_syn = tb_groups["syn+synm"]
    tbn, tbp = enc([p[1] for p in tb_syn]), enc([p[2] for p in tb_syn])

    def znorm(x):
        return (x - x.mean()) / (x.std() + 1e-8)

    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        raw_logits = torch.stack([emb @ tbn.T, emb @ tbp.T], dim=-1)
        print(f"\n[{ds.upper()}]")
        print(f"{'Scale':>6} | {'MSP':>6} {'Var':>6} {'JSD':>6} {'Hyb(0.5)':>8} {'Hyb(0.2)':>8} | {'AURC_MSP':>8} {'AURC_Hyb':>8}")
        for sc in [10.0, 25.0, 50.0, ls_default, 120.0]:
            p1 = torch.softmax(raw_logits * sc, dim=-1).numpy()[:, :, 1]
            mp = p1.mean(1)
            err = ((mp >= 0.5).astype(np.int64) != y).astype(np.int64)
            msp = 1.0 - np.maximum(mp, 1.0 - mp)
            var = p1.var(1)
            jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
            hyb5 = 0.5 * znorm(msp) + 0.5 * znorm(jsd)
            hyb2 = 0.8 * znorm(msp) + 0.2 * znorm(jsd)
            print(f"{sc:6.1f} | {roc_auc_score(err, msp):6.4f} {roc_auc_score(err, var):6.4f} {roc_auc_score(err, jsd):6.4f} {roc_auc_score(err, hyb5):8.4f} {roc_auc_score(err, hyb2):8.4f} | {compute_aurc(err, msp):8.4f} {compute_aurc(err, hyb2):8.4f}")

    # PAD-UFES-20 5-class temperature & hybrid
    valid = pad_y_mc >= 0
    ym_all = pad_y_mc[valid]
    raw_mc = torch.einsum("nd,mcd->nmc", pad_emb[valid], mc_txt)
    print(f"\n[PAD-UFES-20 5-CLASS]")
    print(f"{'Scale':>6} | {'MSP':>6} {'Var':>6} {'JSD':>6} {'Hyb(0.5)':>8} {'Hyb(0.2)':>8} | {'AURC_MSP':>8} {'AURC_Hyb':>8}")
    for sc in [10.0, 25.0, 50.0, ls_default, 120.0]:
        probs = torch.softmax(raw_mc * sc, dim=-1).numpy()
        mp = probs.mean(1)
        err = (mp.argmax(1) != ym_all).astype(np.int64)
        msp = 1.0 - mp.max(1)
        var = probs.var(1).mean(1)
        jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
        hyb5 = 0.5 * znorm(msp) + 0.5 * znorm(jsd)
        hyb2 = 0.8 * znorm(msp) + 0.2 * znorm(jsd)
        print(f"{sc:6.1f} | {roc_auc_score(err, msp):6.4f} {roc_auc_score(err, var):6.4f} {roc_auc_score(err, jsd):6.4f} {roc_auc_score(err, hyb5):8.4f} {roc_auc_score(err, hyb2):8.4f} | {compute_aurc(err, msp):8.4f} {compute_aurc(err, hyb2):8.4f}")


if __name__ == "__main__":
    main()
