import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import shutil
import torch
import numpy as np
from PIL import Image
from scipy.stats import rankdata
import open_clip
from utils import (
    BIOMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy,
)

CLASSES_5 = ["MEL", "NV", "BCC", "AK", "BKL"]


@torch.no_grad()
def main():
    os.makedirs("docs/assets/cases", exist_ok=True)
    for fn in ["fig1_risk_coverage.png", "fig2_latency_pareto.png", "fig3_prompt_taxonomy.png", "fig4_qualitative.png"]:
        shutil.copy2(f"figures/{fn}", f"docs/assets/{fn}")

    model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    cases = []

    # --- 4 Shenzhen CXR cases (2 silent failures + 2 confident correct) ---
    cxr_paths, cxr_y = load_cxr_dataset("data/cxr/shenzhen")
    cxr_emb = torch.load("cache/biomedclip_shenzhen.pt", map_location="cpu", weights_only=True)
    tb_c, tb_g = load_tb_prompts()
    cn, cp = enc([tb_c["neg"]])[0], enc([tb_c["pos"]])[0]
    p_c = torch.softmax(torch.stack([cxr_emb @ cn, cxr_emb @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
    pred_c = (p_c >= 0.5).astype(int)
    conf_c = np.maximum(p_c, 1.0 - p_c)

    tb_syn = tb_g["syn+synm"]
    pn, pp = enc([x[0] for x in tb_syn]), enc([x[1] for x in tb_syn])
    p1_pd = torch.softmax(torch.stack([cxr_emb @ pn.T, cxr_emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    jsd_cxr = binary_entropy(p1_pd.mean(1)) - binary_entropy(p1_pd).mean(1)
    var_cxr = p1_pd.var(1)
    pct_cxr = rankdata(jsd_cxr) / len(cxr_y) * 100.0

    # Pick 2 silent failures (wrong, high conf, high JSD) + 2 clear correct (right, low JSD)
    fail_idx = np.where((pred_c != cxr_y) & (conf_c > 0.80) & (pct_cxr > 85.0))[0]
    fail_idx = fail_idx[np.argsort(-(conf_c[fail_idx] + pct_cxr[fail_idx] / 100.0))][:2]
    ok_tb = np.where((pred_c == 1) & (cxr_y == 1) & (pct_cxr < 25.0))[0][:1]
    ok_norm = np.where((pred_c == 0) & (cxr_y == 0) & (pct_cxr < 25.0))[0][:1]
    cxr_picks = list(fail_idx) + list(ok_tb) + list(ok_norm)

    for k, idx in enumerate(cxr_picks):
        fname = f"cxr_{k+1}.jpg"
        Image.open(cxr_paths[idx]).convert("RGB").resize((256, 256)).save(f"docs/assets/cases/{fname}", quality=90)
        mp = float(p1_pd[idx].mean())
        ens_pred = 1 if mp >= 0.5 else 0
        flip = float(((p1_pd[idx] >= 0.5).astype(int) != ens_pred).mean())
        prompts_out = []
        for m_i, (_, pos_t) in enumerate(tb_syn):
            pm = float(p1_pd[idx, m_i])
            prompts_out.append({
                "prompt": pos_t,
                "pred": "Tuberculosis" if pm >= 0.5 else "Normal",
                "conf": round(max(pm, 1.0 - pm) * 100, 1),
            })
        cases.append({
            "id": f"cxr_{k+1}",
            "modality": "Shenzhen CXR",
            "tag": "Silent Failure" if pred_c[idx] != cxr_y[idx] else "Consistent Correct",
            "is_error": bool(pred_c[idx] != cxr_y[idx]),
            "image": f"assets/cases/{fname}",
            "filename": os.path.basename(cxr_paths[idx]),
            "gt": "Tuberculosis" if cxr_y[idx] == 1 else "Normal",
            "canon_pred": "Tuberculosis" if pred_c[idx] == 1 else "Normal",
            "canon_conf": round(float(conf_c[idx]) * 100, 1),
            "ens_pred": "Tuberculosis" if ens_pred == 1 else "Normal",
            "jsd": round(float(jsd_cxr[idx]), 4),
            "var": round(float(var_cxr[idx]), 4),
            "flip": round(flip * 100, 0),
            "jsd_top_pct": round(100.0 - float(pct_cxr[idx]), 1),
            "flagged": bool(pct_cxr[idx] >= 75.0),
            "prompts": prompts_out,
        })

    # --- 4 PAD-UFES-20 5-Class cases (2 silent failures + 2 confident correct) ---
    pad_paths, _, pad_ym, _ = load_pad_ufes()
    valid = np.where(pad_ym >= 0)[0]
    ym = pad_ym[valid]
    pad_emb = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[valid]
    _, _, mc_g = load_derm_prompts()
    mc_list = mc_g["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    p_mc_c = torch.softmax((pad_emb @ mc_txt[0].T) * ls, dim=-1).numpy()
    pred_mc_c = p_mc_c.argmax(1)
    conf_mc_c = p_mc_c.max(1)
    probs_mc = torch.softmax(torch.einsum("nd,mcd->nmc", pad_emb, mc_txt) * ls, dim=-1).numpy()
    mp_mc = probs_mc.mean(1)
    pred_mc_e = mp_mc.argmax(1)
    jsd_mc = multiclass_entropy(mp_mc) - multiclass_entropy(probs_mc).mean(1)
    var_mc = probs_mc.var(1).mean(1)
    pct_mc = rankdata(jsd_mc) / len(ym) * 100.0

    fail_d = np.where((pred_mc_c != ym) & (conf_mc_c > 0.75) & (pct_mc > 85.0))[0]
    fail_d = fail_d[np.argsort(-(conf_mc_c[fail_d] + pct_mc[fail_d] / 100.0))][:2]
    ok_d = np.where((pred_mc_c == ym) & (pred_mc_e == ym) & (pct_mc < 20.0))[0][:2]
    derm_picks = list(fail_d) + list(ok_d)

    for k, vi in enumerate(derm_picks):
        orig = valid[vi]
        fname = f"derm_{k+1}.jpg"
        Image.open(pad_paths[orig]).convert("RGB").resize((256, 256)).save(f"docs/assets/cases/{fname}", quality=90)
        flip = float((probs_mc[vi].argmax(1) != pred_mc_e[vi]).mean())
        prompts_out = []
        for m_i, row in enumerate(mc_list):
            pi = int(probs_mc[vi, m_i].argmax())
            prompts_out.append({
                "prompt": row[pi],
                "pred": CLASSES_5[pi],
                "conf": round(float(probs_mc[vi, m_i, pi]) * 100, 1),
            })
        cases.append({
            "id": f"derm_{k+1}",
            "modality": "PAD-UFES-20 (5-Class)",
            "tag": "Silent Failure" if pred_mc_c[vi] != ym[vi] else "Consistent Correct",
            "is_error": bool(pred_mc_c[vi] != ym[vi]),
            "image": f"assets/cases/{fname}",
            "filename": os.path.basename(pad_paths[orig]),
            "gt": CLASSES_5[ym[vi]],
            "canon_pred": CLASSES_5[pred_mc_c[vi]],
            "canon_conf": round(float(conf_mc_c[vi]) * 100, 1),
            "ens_pred": CLASSES_5[pred_mc_e[vi]],
            "jsd": round(float(jsd_mc[vi]), 4),
            "var": round(float(var_mc[vi]), 4),
            "flip": round(flip * 100, 0),
            "jsd_top_pct": round(max(0.1, 100.0 - float(pct_mc[vi])), 1),
            "flagged": bool(pct_mc[vi] >= 75.0),
            "prompts": prompts_out,
        })

    with open("docs/demo_data.json", "w") as f:
        json.dump(cases, f, indent=2)
    print(f"exported {len(cases)} real cases to docs/demo_data.json")


if __name__ == "__main__":
    main()
