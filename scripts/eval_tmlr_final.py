import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
import open_clip
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
from utils import (
    BIOMEDCLIP_ID, PUBMEDCLIP_ID, PLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_ham_binary, load_ham5, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc, compute_fpr95,
    cc_zscore, cc_percentile, cluster_bootstrap_diff_p, delong_p_value, holm_bonferroni,
)
from scripts.eval_ccpd_stress import streaming_ccpd_scores


def run_unit_tests():
    # 1. JSD == 0 on identical distributions and >= 0 on random distributions
    p_same = np.repeat(np.array([[0.2, 0.5, 0.3]]), 6, axis=0)[None, :, :]
    jsd_same = multiclass_entropy(p_same.mean(1)) - multiclass_entropy(p_same).mean(1)
    assert np.allclose(jsd_same, 0.0, atol=1e-12), f"JSD identical failed: {jsd_same}"
    rng = np.random.default_rng(0)
    raw = rng.dirichlet([1.0, 1.0, 1.0], size=(50, 8))
    jsd_rand = multiclass_entropy(raw.mean(1)) - multiclass_entropy(raw).mean(1)
    assert np.all(jsd_rand >= -1e-12), "JSD negative!"

    # 2. Tie-safe AURC invariance to permutation of identical scores
    errs = np.array([1, 0, 1, 0, 0, 1, 0, 1], dtype=np.int64)
    scores_tied = np.array([0.5, 0.5, 0.5, 0.5, 0.2, 0.2, 0.9, 0.9])
    a1 = compute_aurc(errs, scores_tied)
    perm = rng.permutation(len(errs))
    a2 = compute_aurc(errs[perm], scores_tied[perm])
    assert abs(a1 - a2) < 1e-12, f"Tie-safe AURC order-dependent: {a1} vs {a2}"

    # 3. Holm-Bonferroni sanity check
    hb = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(hb["a"], 0.03) and np.isclose(hb["c"], 0.06) and np.isclose(hb["b"], 0.06)

    # 4. Strictly causal streaming invariance to future values
    s = rng.normal(size=30)
    pr = rng.integers(0, 2, size=30)
    out1 = streaming_ccpd_scores(s, pr, window=16, lam=1.0, rng=None)
    s_mod = s.copy()
    s_mod[20:] += 100.0  # perturb future samples
    out2 = streaming_ccpd_scores(s_mod, pr, window=16, lam=1.0, rng=None)
    assert np.allclose(out1[:20], out2[:20], atol=1e-12), "Streaming leaked future samples!"
    print("[PASS] All 4 unit tests (JSD, tie-safe AURC, Holm-Bonferroni, strict causal streaming).")


def summarize(err, score):
    return {
        "auroc": float(roc_auc_score(err, score)),
        "aurc": compute_aurc(err, score),
        "eaurc": compute_eaurc(err, score),
        "fpr95": compute_fpr95(err, score),
    }


def clf_metrics(y_true, y_pred):
    counts = np.bincount(y_true)
    return {
        "acc": float((y_pred == y_true).mean()),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "majority_baseline": float(counts.max() / len(y_true)),
    }


@torch.no_grad()
def main():
    run_unit_tests()
    os.makedirs("results", exist_ok=True)
    out = {}

    model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc_bio(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    # 1. Classification metrics + Energy + Entropy + CC-MSP + HAM5 TTA + PAD binary
    tb_canon, tb_groups = load_tb_prompts()
    cn, cp = enc_bio([tb_canon["neg"]])[0], enc_bio([tb_canon["pos"]])[0]
    syn = tb_groups["syn+synm"]
    pn, pp = enc_bio([p[0] for p in syn]), enc_bio([p[1] for p in syn])

    print("\n=== CXR: Classification Metrics + Energy + CC-MSP vs CC-PD ===")
    out["cxr"] = {}
    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        logits = torch.stack([emb @ cn, emb @ cp], dim=-1) * ls
        p_c = torch.softmax(logits, dim=-1).numpy()[:, 1]
        pred_c = (p_c >= 0.5).astype(np.int64)
        err_c = (pred_c != y).astype(np.int64)
        msp_c = 1.0 - np.maximum(p_c, 1.0 - p_c)
        ent_c = binary_entropy(p_c)
        energy_c = -torch.logsumexp(logits, dim=-1).numpy()
        cc_msp_z = cc_zscore(msp_c, pred_c)
        cc_msp_pct = cc_percentile(msp_c, pred_c)

        p1 = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        jsd = binary_entropy(p1.mean(1)) - binary_entropy(p1).mean(1)
        var = p1.var(1)
        cc_z = cc_zscore(jsd, pred_c)
        cc_pct = cc_percentile(var, pred_c)

        out["cxr"][ds] = {
            "clf": clf_metrics(y, pred_c),
            "msp": summarize(err_c, msp_c),
            "entropy": summarize(err_c, ent_c),
            "energy": summarize(err_c, energy_c),
            "cc_msp_z": summarize(err_c, cc_msp_z),
            "cc_msp_pct": summarize(err_c, cc_msp_pct),
            "cc_z_jsd": summarize(err_c, cc_z),
            "cc_pct_var": summarize(err_c, cc_pct),
            "delong_ccpct_vs_ccmsp": delong_p_value(err_c, cc_pct, cc_msp_pct),
        }
        cm = out["cxr"][ds]["clf"]
        print(
            f"  {ds:10s}: acc={cm['acc']:.3f} bal={cm['bal_acc']:.3f} f1={cm['macro_f1']:.3f} maj={cm['majority_baseline']:.3f} | "
            f"MSP={out['cxr'][ds]['msp']['auroc']:.3f} Energy={out['cxr'][ds]['energy']['auroc']:.3f} | "
            f"CC-MSP(z/pct)={out['cxr'][ds]['cc_msp_z']['auroc']:.3f}/{out['cxr'][ds]['cc_msp_pct']['auroc']:.3f} | "
            f"CC-PD(z/pct)={out['cxr'][ds]['cc_z_jsd']['auroc']:.3f}/{out['cxr'][ds]['cc_pct_var']['auroc']:.3f}"
        )

    # 2. Dermatology: HAM5 (including TTA!), PAD5, PAD binary
    d_canon, d_bin_g, mc_g = load_derm_prompts()
    mc_list = mc_g["syn+synm"]
    mc_txt = enc_bio([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    ds_h5, y_h5 = load_ham5()
    les_h5 = np.array(ds_h5["lesion_id"])
    emb_h5 = torch.load("cache/biomedclip_ham5.pt", map_location="cpu", weights_only=True)
    tta_std_h5 = torch.load("cache/biomedclip_tta_standard_ham5.pt", map_location="cpu", weights_only=True)
    tta_safe_h5 = torch.load("cache/biomedclip_tta_safe_ham5.pt", map_location="cpu", weights_only=True)

    logits_h5 = (emb_h5 @ mc_txt[0].T) * ls
    p_h5 = torch.softmax(logits_h5, dim=-1).numpy()
    pred_h5 = p_h5.argmax(1)
    err_h5 = (pred_h5 != y_h5).astype(np.int64)
    msp_h5 = 1.0 - p_h5.max(1)
    mcm_h5 = 1.0 - torch.softmax(emb_h5 @ mc_txt[0].T, dim=-1).numpy().max(1)
    ent_h5 = multiclass_entropy(p_h5)
    energy_h5 = -torch.logsumexp(logits_h5, dim=-1).numpy()
    pr_h5 = torch.softmax(torch.einsum("nd,mcd->nmc", emb_h5, mc_txt) * ls, dim=-1).numpy()
    jsd_h5 = multiclass_entropy(pr_h5.mean(1)) - multiclass_entropy(pr_h5).mean(1)
    pt_std_h5 = torch.softmax(torch.einsum("nkd,cd->nkc", tta_std_h5, mc_txt[0]) * ls, dim=-1).numpy()
    jsd_std_h5 = multiclass_entropy(pt_std_h5.mean(1)) - multiclass_entropy(pt_std_h5).mean(1)
    pt_safe_h5 = torch.softmax(torch.einsum("nkd,cd->nkc", tta_safe_h5, mc_txt[0]) * ls, dim=-1).numpy()
    jsd_safe_h5 = multiclass_entropy(pt_safe_h5.mean(1)) - multiclass_entropy(pt_safe_h5).mean(1)

    out["ham5"] = {
        "clf": clf_metrics(y_h5, pred_h5),
        "msp": summarize(err_h5, msp_h5),
        "mcm": summarize(err_h5, mcm_h5),
        "entropy": summarize(err_h5, ent_h5),
        "energy": summarize(err_h5, energy_h5),
        "pd_jsd": summarize(err_h5, jsd_h5),
        "std_tta_jsd": summarize(err_h5, jsd_std_h5),
        "safe_tta_jsd": summarize(err_h5, jsd_safe_h5),
        "diff_pd_vs_std_tta": cluster_bootstrap_diff_p(err_h5, jsd_h5, jsd_std_h5, les_h5, roc_auc_score, n_boot=2000),
        "diff_pd_vs_safe_tta": cluster_bootstrap_diff_p(err_h5, jsd_h5, jsd_safe_h5, les_h5, roc_auc_score, n_boot=2000),
    }
    cm = out["ham5"]["clf"]
    print(
        f"\nHAM5 (N={len(y_h5)}): acc={cm['acc']:.3f} bal={cm['bal_acc']:.3f} f1={cm['macro_f1']:.3f} maj={cm['majority_baseline']:.3f}\n"
        f"  MSP={out['ham5']['msp']['auroc']:.3f} MCM={out['ham5']['mcm']['auroc']:.3f} Energy={out['ham5']['energy']['auroc']:.3f} "
        f"PD-JSD={out['ham5']['pd_jsd']['auroc']:.3f} | StdTTA={out['ham5']['std_tta_jsd']['auroc']:.3f} (AURC {out['ham5']['std_tta_jsd']['aurc']:.3f}, E-AURC {out['ham5']['std_tta_jsd']['eaurc']:.3f}, FPR95 {out['ham5']['std_tta_jsd']['fpr95']:.3f}) | "
        f"SafeTTA={out['ham5']['safe_tta_jsd']['auroc']:.3f} (AURC {out['ham5']['safe_tta_jsd']['aurc']:.3f}, E-AURC {out['ham5']['safe_tta_jsd']['eaurc']:.3f}, FPR95 {out['ham5']['safe_tta_jsd']['fpr95']:.3f})\n"
        f"  Lesion-boot diff PD vs SafeTTA: {out['ham5']['diff_pd_vs_safe_tta'][0]:+.4f} (p={out['ham5']['diff_pd_vs_safe_tta'][1]:.3g})"
    )

    # PAD5 + PAD binary
    _, pad_yb, pad_ym, df_pad = load_pad_ufes()
    emb_pad_all = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)
    m5 = pad_ym >= 0
    logits_p5 = (emb_pad_all[m5] @ mc_txt[0].T) * ls
    p_p5 = torch.softmax(logits_p5, dim=-1).numpy()
    pred_p5 = p_p5.argmax(1)
    err_p5 = (pred_p5 != pad_ym[m5]).astype(np.int64)
    out["pad5"] = {
        "clf": clf_metrics(pad_ym[m5], pred_p5),
        "entropy": summarize(err_p5, multiclass_entropy(p_p5)),
        "energy": summarize(err_p5, -torch.logsumexp(logits_p5, dim=-1).numpy()),
    }
    print(f"PAD5 clf: {out['pad5']['clf']} | Entropy={out['pad5']['entropy']['auroc']:.3f} Energy={out['pad5']['energy']['auroc']:.3f}")

    # PAD binary
    dcn, dcp = enc_bio([d_canon["neg"]])[0], enc_bio([d_canon["pos"]])[0]
    dsyn = d_bin_g["syn+synm"]
    dpn, dpp = enc_bio([p[0] for p in dsyn]), enc_bio([p[1] for p in dsyn])
    lg_pb = torch.stack([emb_pad_all @ dcn, emb_pad_all @ dcp], dim=-1) * ls
    p_pb = torch.softmax(lg_pb, dim=-1).numpy()[:, 1]
    pred_pb = (p_pb >= 0.5).astype(np.int64)
    err_pb = (pred_pb != pad_yb).astype(np.int64)
    msp_pb = 1.0 - np.maximum(p_pb, 1.0 - p_pb)
    p1_pb = torch.softmax(torch.stack([emb_pad_all @ dpn.T, emb_pad_all @ dpp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    jsd_pb = binary_entropy(p1_pb.mean(1)) - binary_entropy(p1_pb).mean(1)
    cc_pb = cc_zscore(jsd_pb, pred_pb)
    out["pad_binary"] = {
        "clf": clf_metrics(pad_yb, pred_pb),
        "msp": summarize(err_pb, msp_pb),
        "pd_jsd": summarize(err_pb, jsd_pb),
        "cc_z_jsd": summarize(err_pb, cc_pb),
    }
    print(f"PAD binary (N={len(pad_yb)}): clf={out['pad_binary']['clf']} | MSP={out['pad_binary']['msp']['auroc']:.3f} PD-JSD={out['pad_binary']['pd_jsd']['auroc']:.3f} CC-Z={out['pad_binary']['cc_z_jsd']['auroc']:.3f}")

    # 3. Equal-M (M=6) Controlled Negation Ablation across all 4 VLMs!
    print("\n=== EQUAL-M (M=6) NEGATION ABLATION ACROSS ALL 4 VLMS (Prompt Var AUROC) ===")
    syn6 = tb_groups["syntactic"]      # 6
    synm6 = tb_groups["synonym"]       # 6
    neg6 = tb_groups["negation"]       # 6
    mix_aff6 = syn6[:3] + synm6[:3]    # 6 affirmative
    mix_neg6 = syn6[:3] + neg6[:3]     # 6 with negation

    out["equal_m6_negation"] = {}

    def eval_m6(mname, enc_fn, ls_val):
        out["equal_m6_negation"][mname] = {}
        for ds in ["montgomery", "shenzhen"]:
            _, y = load_cxr_dataset(f"data/cxr/{ds}")
            emb = torch.load(f"cache/{mname}_{ds}.pt", map_location="cpu", weights_only=True)
            cn_m, cp_m = enc_fn([tb_canon["neg"]])[0], enc_fn([tb_canon["pos"]])[0]
            p_c = torch.softmax(torch.stack([emb @ cn_m, emb @ cp_m], dim=-1) * ls_val, dim=-1).numpy()[:, 1]
            err_c = ((p_c >= 0.5).astype(np.int64) != y).astype(np.int64)
            res = {}
            for gname, pairs in [("aff6_mix", mix_aff6), ("neg6_mix", mix_neg6), ("syn6", syn6), ("synm6", synm6)]:
                pn_m, pp_m = enc_fn([p[0] for p in pairs]), enc_fn([p[1] for p in pairs])
                p1 = torch.softmax(torch.stack([emb @ pn_m.T, emb @ pp_m.T], dim=-1) * ls_val, dim=-1).numpy()[:, :, 1]
                res[gname] = float(roc_auc_score(err_c, p1.var(1)))
                if gname == "aff6_mix":
                    v_aff = p1.var(1)
                elif gname == "neg6_mix":
                    v_neg = p1.var(1)
            res["delta_neg_vs_aff6"] = res["neg6_mix"] - res["aff6_mix"]
            res["delong_p"] = delong_p_value(err_c, v_aff, v_neg)
            out["equal_m6_negation"][mname][ds] = res
            print(f"  {mname:10s} {ds:10s}: Aff-6={res['aff6_mix']:.3f} vs Neg-6={res['neg6_mix']:.3f} (delta={res['delta_neg_vs_aff6']:+.3f}, p={res['delong_p']:.3g})")

    eval_m6("biomedclip", enc_bio, ls)
    del model
    torch.cuda.empty_cache()

    for mname, hf_id in [("pubmedclip", PUBMEDCLIP_ID), ("plip", PLIP_ID)]:
        hf_m = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
        hf_p = CLIPProcessor.from_pretrained(hf_id)
        ls_h = hf_m.logit_scale.exp().item()
        def _enc_hf(texts, m=hf_m, p=hf_p):
            inp = p(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            f = m.get_text_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            return (f / f.norm(dim=-1, keepdim=True)).cpu()
        eval_m6(mname, _enc_hf, ls_h)
        del hf_m, hf_p
        torch.cuda.empty_cache()

    oc_m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    oc_tok = open_clip.get_tokenizer("ViT-B-16")
    oc_m = oc_m.to(DEVICE).eval()
    ls_oc = oc_m.logit_scale.exp().item()
    def _enc_oc(texts):
        f = oc_m.encode_text(oc_tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()
    eval_m6("openaiclip", _enc_oc, ls_oc)
    del oc_m
    torch.cuda.empty_cache()

    # 4. FP16 vs FP32 AUROC parity check on Montgomery CXR (N=138)
    model2, prep2 = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    model2 = model2.to(DEVICE).eval()
    m_paths, m_y = load_cxr_dataset("data/cxr/montgomery")
    embs_32, embs_16 = [], []
    for i in range(0, len(m_paths), 32):
        batch = torch.stack([prep2(Image.open(p).convert("RGB")) for p in m_paths[i:i+32]]).to(DEVICE)
        v32 = model2.encode_image(batch)
        embs_32.append((v32 / v32.norm(dim=-1, keepdim=True)).cpu())
        with torch.amp.autocast("cuda", dtype=torch.float16):
            v16 = model2.encode_image(batch)
        embs_16.append((v16.float() / v16.float().norm(dim=-1, keepdim=True)).cpu())
    e32, e16 = torch.cat(embs_32), torch.cat(embs_16)
    def _m_auc(e):
        pc = torch.softmax(torch.stack([e @ cn, e @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
        ec = ((pc >= 0.5).astype(np.int64) != m_y).astype(np.int64)
        p1 = torch.softmax(torch.stack([e @ pn.T, e @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        jsd = binary_entropy(p1.mean(1)) - binary_entropy(p1).mean(1)
        return float(roc_auc_score(ec, jsd))
    a32, a16 = _m_auc(e32), _m_auc(e16)
    out["fp16_parity_montgomery"] = {"fp32_auroc": a32, "fp16_auroc": a16, "abs_diff": abs(a32 - a16)}
    print(f"\nFP16 vs FP32 AUROC parity (Montgomery): FP32={a32:.4f}, FP16={a16:.4f} (|diff|={abs(a32-a16):.5f})")

    with open("results/tmlr_final_checks.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved results/tmlr_final_checks.json")


if __name__ == "__main__":
    main()
