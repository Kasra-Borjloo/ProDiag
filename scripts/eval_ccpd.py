import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import open_clip
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_ham_binary, load_ham5, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc, shrinkage_cc, znorm,
)


@torch.no_grad()
def main():
    model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    tb_canon, tb_groups = load_tb_prompts()
    _, bin_groups, mc_groups = load_derm_prompts()

    # 1. HAM10000 Binary Simpson's paradox breakdown
    _, ham_y = load_ham_binary()
    ham_emb = torch.load("cache/biomedclip_ham10000.pt", map_location="cpu", weights_only=True)
    syn_b = bin_groups["syntactic"]
    pn_b, pp_b = enc([x[0] for x in syn_b]), enc([x[1] for x in syn_b])
    p1_h = torch.softmax(torch.stack([ham_emb @ pn_b.T, ham_emb @ pp_b.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    mp_h = p1_h.mean(1)
    pred_h = (mp_h >= 0.5).astype(np.int64)
    err_h = (pred_h != ham_y).astype(np.int64)
    var_h = p1_h.var(1)
    jsd_h = binary_entropy(mp_h) - binary_entropy(p1_h).mean(1)

    tp, tn = (pred_h == 1) & (ham_y == 1), (pred_h == 0) & (ham_y == 0)
    fp, fn = (pred_h == 1) & (ham_y == 0), (pred_h == 0) & (ham_y == 1)
    print("=== 1. HAM10000 SIMPSON'S PARADOX DIAGNOSIS ===")
    print(f"TP={tp.sum()} (var={var_h[tp].mean():.5f}) | FP={fp.sum()} (var={var_h[fp].mean():.5f}) -> Within-Malig Var AUROC={roc_auc_score(err_h[pred_h==1], var_h[pred_h==1]):.4f}")
    print(f"TN={tn.sum()} (var={var_h[tn].mean():.5f}) | FN={fn.sum()} (var={var_h[fn].mean():.5f}) -> Within-Benign Var AUROC={roc_auc_score(err_h[pred_h==0], var_h[pred_h==0]):.4f}")

    # 2. Shrinkage CC-PD sweep across all 5 tasks
    tb_syn = tb_groups["syn+synm"]
    tbn, tbp = enc([p[0] for p in tb_syn]), enc([p[1] for p in tb_syn])
    tasks = []
    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        p1 = torch.softmax(torch.stack([emb @ tbn.T, emb @ tbp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        tasks.append((ds, (pred != y).astype(np.int64), pred, binary_entropy(mp) - binary_entropy(p1).mean(1)))

    tasks.append(("ham_binary", err_h, pred_h, jsd_h))

    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)
    _, ham5_y = load_ham5()
    _, _, pad_ym, _ = load_pad_ufes()
    pad_m = pad_ym >= 0
    for name, emb, y in [
        ("ham5", torch.load("cache/biomedclip_ham5.pt", map_location="cpu", weights_only=True), ham5_y),
        ("pad_ufes_5class", torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[pad_m], pad_ym[pad_m]),
    ]:
        probs = torch.softmax(torch.einsum("nd,mcd->nmc", emb, mc_txt) * ls, dim=-1).numpy()
        mp = probs.mean(1)
        pred = mp.argmax(1)
        tasks.append((name, (pred != y).astype(np.int64), pred, multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)))

    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    print("\n=== 2. SHRINKAGE CC-PD SWEEP (AUROC / E-AURC) ===")
    for name, err, pred, jsd in tasks:
        row = " | ".join(f"{roc_auc_score(err, shrinkage_cc(jsd, pred, l)):.3f}/{compute_eaurc(err, shrinkage_cc(jsd, pred, l)):.3f}" for l in lams)
        print(f"{name:<16} | {row}")

    # 3. Temperature sensitivity on Shenzhen CXR
    print("\n=== 3. TEMPERATURE SENSITIVITY (SHENZHEN CXR) ===")
    _, y_sh = load_cxr_dataset("data/cxr/shenzhen")
    emb_sh = torch.load("cache/biomedclip_shenzhen.pt", map_location="cpu", weights_only=True)
    raw = torch.stack([emb_sh @ tbn.T, emb_sh @ tbp.T], dim=-1)
    for sc in [10.0, 25.0, 50.0, ls, 120.0]:
        p1 = torch.softmax(raw * sc, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        err = ((mp >= 0.5).astype(np.int64) != y_sh).astype(np.int64)
        msp = 1.0 - np.maximum(mp, 1.0 - mp)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        print(f"scale={sc:5.1f} | MSP={roc_auc_score(err, msp):.4f} Var={roc_auc_score(err, p1.var(1)):.4f} JSD={roc_auc_score(err, jsd):.4f}")

    # 4. Cheap hybrid (PD + 2x/4x Safe TTA) on Montgomery
    print("\n=== 4. CHEAP HYBRID (PD + K_small SAFE TTA ON MONTGOMERY) ===")
    cn, cp = enc([tb_canon["neg"]])[0], enc([tb_canon["pos"]])[0]
    tta_safe = torch.load("cache/biomedclip_tta_safe_montgomery.pt", map_location="cpu", weights_only=True)
    _, err_m, _, jsd_m = tasks[0]
    for k in [2, 4, 8, 16]:
        sub = tta_safe[:, :k, :]
        pt = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", sub, cn), torch.einsum("nkd,d->nk", sub, cp)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        jsd_t = binary_entropy(pt.mean(1)) - binary_entropy(pt).mean(1)
        hyb = 0.5 * znorm(jsd_m) + 0.5 * znorm(jsd_t)
        print(f"K={k:2d} -> TTA-only JSD={roc_auc_score(err_m, jsd_t):.4f} | PD+TTA Hybrid={roc_auc_score(err_m, hyb):.4f} (AURC={compute_aurc(err_m, hyb):.4f})")


if __name__ == "__main__":
    main()
