import os
import json
import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import open_clip
from sklearn.metrics import roc_auc_score, roc_curve
from run_poc import load_cxr_dataset, binary_entropy, compute_aurc, MODEL_ID, DEVICE
from ablate_prompts import load_prompt_groups
from run_derm import load_pad_ufes, load_derm_prompts, multiclass_entropy
from run_ham5 import load_ham5
from run_tta import get_tta_transform, K
from test_fixes import cc_zscore, cc_percentile


def compute_eaurc(errors, scores):
    aurc = compute_aurc(errors, scores)
    oracle_aurc = compute_aurc(errors, errors.astype(np.float64))
    return float(aurc - oracle_aurc)


def compute_fpr95(errors, scores):
    fpr, tpr, _ = roc_curve(errors, scores)
    idx = np.searchsorted(tpr, 0.95, side="left")
    idx = min(idx, len(fpr) - 1)
    return float(fpr[idx])


def full_metrics(errors, scores):
    return {
        "auroc": float(roc_auc_score(errors, scores)),
        "aurc": float(compute_aurc(errors, scores)),
        "eaurc": float(compute_eaurc(errors, scores)),
        "fpr95": float(compute_fpr95(errors, scores)),
    }


@torch.no_grad()
def get_tta_seeded(model, paths, mode, seed, cache_path, k=K, img_batch=4):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(seed)
    feats = []
    for i in tqdm(range(0, len(paths), img_batch), desc=os.path.basename(cache_path)):
        chunk = paths[i:i + img_batch]
        views = []
        for p in chunk:
            img = base_resize(Image.open(p).convert("RGB"))
            for _ in range(k):
                views.append(tf(img))
        x = torch.stack(views).to(DEVICE)
        f = model.encode_image(x)
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().view(len(chunk), k, -1))
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def main():
    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    out = {"cxr_multiseed_tta": {}, "full_metrics": {}}

    # ---- 1. CXR: Full metrics + 3-Seed Image-TTA (seeds 42, 123, 2025) ----
    tb_syn = load_prompt_groups("prompts_tb.yaml")["syn+synm"]
    pn, pp = enc([p[1] for p in tb_syn]), enc([p[2] for p in tb_syn])
    with open("prompts_tb.yaml") as f:
        tb_c = yaml.safe_load(f)["canonical"]
    cn, cp = enc([tb_c["neg"]])[0], enc([tb_c["pos"]])[0]

    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        p1 = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != y).astype(np.int64)
        msp = 1.0 - np.maximum(mp, 1.0 - mp)
        var = p1.var(1)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        cc_var = cc_percentile(var, pred)
        cc_jsd = cc_zscore(jsd, pred)

        print(f"\n================ {ds.upper()} (N={len(y)}, err={err.mean():.3f}) ================")
        print(f"{'Method':<22} | {'AUROC':>7} {'AURC':>7} {'E-AURC':>7} {'FPR95':>7}")
        ds_res = {}
        for name, sc in [("MSP", msp), ("Prompt Var", var), ("Prompt JSD", jsd), ("CC-PD (Pct Var)", cc_var), ("CC-PD (Z JSD)", cc_jsd)]:
            m = full_metrics(err, sc)
            ds_res[name] = m
            print(f"{name:<22} | {m['auroc']:>7.4f} {m['aurc']:>7.4f} {m['eaurc']:>7.4f} {m['fpr95']:>7.4f}")

        # 3-seed TTA
        out["cxr_multiseed_tta"][ds] = {}
        for mode in ["standard", "safe"]:
            seed_metrics = []
            for seed in [42, 123, 2025]:
                cpath = f"cache/biomedclip_tta_{mode}_{ds}.pt" if seed == 42 else f"cache/biomedclip_tta_{mode}_{ds}_s{seed}.pt"
                tta = get_tta_seeded(model, paths, mode, seed, cpath)
                p1_t = torch.softmax(torch.stack([torch.einsum("nkd,d->nk", tta, cn), torch.einsum("nkd,d->nk", tta, cp)], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
                mp_t = p1_t.mean(1)
                err_t = ((mp_t >= 0.5).astype(np.int64) != y).astype(np.int64)
                jsd_t = binary_entropy(mp_t) - binary_entropy(p1_t).mean(1)
                seed_metrics.append(full_metrics(err_t, jsd_t))
            agg = {
                k: (float(np.mean([sm[k] for sm in seed_metrics])), float(np.std([sm[k] for sm in seed_metrics])))
                for k in ["auroc", "aurc", "eaurc", "fpr95"]
            }
            out["cxr_multiseed_tta"][ds][mode] = agg
            print(f"{mode.upper() + ' TTA (3-seed)':<22} | {agg['auroc'][0]:.4f}±{agg['auroc'][1]:.3f} {agg['aurc'][0]:.4f}±{agg['aurc'][1]:.3f} {agg['eaurc'][0]:.4f}±{agg['eaurc'][1]:.3f} {agg['fpr95'][0]:.4f}±{agg['fpr95'][1]:.3f}")
        out["full_metrics"][ds] = ds_res

    # ---- 2. Dermatology 5-Class: HAM5 & PAD-UFES-20 (E-AURC & FPR95) ----
    _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    _, ham_y = load_ham5()
    _, _, pad_y_mc = load_pad_ufes()
    pad_mask = pad_y_mc >= 0

    derm_specs = [
        ("ham5", torch.load("cache/biomedclip_ham5.pt", map_location="cpu", weights_only=True), ham_y,
         torch.load("cache/biomedclip_tta_standard_ham5.pt", map_location="cpu", weights_only=True),
         torch.load("cache/biomedclip_tta_safe_ham5.pt", map_location="cpu", weights_only=True)),
        ("pad_ufes_5class", torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[pad_mask], pad_y_mc[pad_mask],
         torch.load("cache/biomedclip_tta_standard_padufes.pt", map_location="cpu", weights_only=True)[pad_mask],
         torch.load("cache/biomedclip_tta_safe_padufes.pt", map_location="cpu", weights_only=True)[pad_mask]),
    ]

    for name, emb, y, tta_std, tta_safe in derm_specs:
        probs = torch.softmax(torch.einsum("nd,mcd->nmc", emb, mc_txt) * ls, dim=-1).numpy()
        mp = probs.mean(1)
        pred = mp.argmax(1)
        err = (pred != y).astype(np.int64)
        msp = 1.0 - mp.max(1)
        var = probs.var(1).mean(1)
        jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
        flip = (probs.argmax(2) != pred[:, None]).mean(1)

        print(f"\n================ {name.upper()} (N={len(y)}, err={err.mean():.3f}) ================")
        print(f"{'Method':<22} | {'AUROC':>7} {'AURC':>7} {'E-AURC':>7} {'FPR95':>7}")
        ds_res = {}
        for mname, sc in [("MSP", msp), ("Prompt Var", var), ("Prompt JSD", jsd), ("Prompt Flip", flip)]:
            m = full_metrics(err, sc)
            ds_res[mname] = m
            print(f"{mname:<22} | {m['auroc']:>7.4f} {m['aurc']:>7.4f} {m['eaurc']:>7.4f} {m['fpr95']:>7.4f}")

        for mode, tta in [("Standard TTA (JSD)", tta_std), ("Safe TTA (JSD)", tta_safe)]:
            pt = torch.softmax(torch.einsum("nkd,cd->nkc", tta, mc_txt[0]) * ls, dim=-1).numpy()
            mp_t = pt.mean(1)
            err_t = (mp_t.argmax(1) != y).astype(np.int64)
            jsd_t = multiclass_entropy(mp_t) - multiclass_entropy(pt).mean(1)
            m = full_metrics(err_t, jsd_t)
            ds_res[mode] = m
            print(f"{mode:<22} | {m['auroc']:>7.4f} {m['aurc']:>7.4f} {m['eaurc']:>7.4f} {m['fpr95']:>7.4f}")
        out["full_metrics"][name] = ds_res

    os.makedirs("results", exist_ok=True)
    with open("results/upgrade3_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved results/upgrade3_metrics.json")


if __name__ == "__main__":
    main()
