import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import rankdata
import open_clip
from run_poc import load_cxr_dataset, binary_entropy, MODEL_ID, DEVICE
from ablate_prompts import load_prompt_groups
from run_derm import load_pad_ufes, load_derm_prompts, multiclass_entropy

CLASSES_5 = ["MEL", "NV", "BCC", "AK", "BKL"]


@torch.no_grad()
def main():
    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    # 1) Shenzhen CXR: silent failures caught by Prompt Disagreement
    cxr_paths, cxr_y = load_cxr_dataset("data/cxr/shenzhen")
    cxr_emb = torch.load("cache/biomedclip_shenzhen.pt", map_location="cpu", weights_only=True)
    with open("prompts_tb.yaml") as f:
        tb_c = yaml.safe_load(f)["canonical"]
    cn, cp = enc([tb_c["neg"]])[0], enc([tb_c["pos"]])[0]
    p_c = torch.softmax(torch.stack([cxr_emb @ cn, cxr_emb @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
    pred_c = (p_c >= 0.5).astype(int)
    err_c = (pred_c != cxr_y)
    conf_c = np.maximum(p_c, 1.0 - p_c)

    tb_syn = load_prompt_groups("prompts_tb.yaml")["syn+synm"]
    pn, pp = enc([x[1] for x in tb_syn]), enc([x[2] for x in tb_syn])
    p1_pd = torch.softmax(torch.stack([cxr_emb @ pn.T, cxr_emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    jsd_cxr = binary_entropy(p1_pd.mean(1)) - binary_entropy(p1_pd).mean(1)
    jsd_pct_cxr = rankdata(jsd_cxr) / len(jsd_cxr) * 100.0

    # Wrong, confident (conf > 0.80), yet top-15% JSD
    cand_cxr = np.where(err_c & (conf_c > 0.80) & (jsd_pct_cxr > 85.0))[0]
    cand_cxr = cand_cxr[np.argsort(-(conf_c[cand_cxr] + jsd_pct_cxr[cand_cxr] / 100.0))]
    pick_cxr = cand_cxr[:2]

    # 2) PAD-UFES-20 5-Class: silent failures caught by Prompt Disagreement
    pad_paths, _, pad_y_mc = load_pad_ufes()
    valid = np.where(pad_y_mc >= 0)[0]
    ym = pad_y_mc[valid]
    pad_emb = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[valid]
    _, mc_groups = load_derm_prompts()
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    p_mc_c = torch.softmax((pad_emb @ mc_txt[0].T) * ls, dim=-1).numpy()
    pred_mc_c = p_mc_c.argmax(1)
    err_mc = (pred_mc_c != ym)
    conf_mc = p_mc_c.max(1)

    probs_mc = torch.softmax(torch.einsum("nd,mcd->nmc", pad_emb, mc_txt) * ls, dim=-1).numpy()
    jsd_mc = multiclass_entropy(probs_mc.mean(1)) - multiclass_entropy(probs_mc).mean(1)
    jsd_pct_mc = rankdata(jsd_mc) / len(jsd_mc) * 100.0
    flip_mc = (probs_mc.argmax(2) != pred_mc_c[:, None]).mean(1)

    cand_mc = np.where(err_mc & (conf_mc > 0.75) & (jsd_pct_mc > 85.0))[0]
    cand_mc = cand_mc[np.argsort(-(conf_mc[cand_mc] + jsd_pct_mc[cand_mc] / 100.0))]
    pick_mc = cand_mc[:2]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6))
    for i, idx in enumerate(pick_cxr):
        img = Image.open(cxr_paths[idx]).convert("RGB").resize((256, 256))
        gt = "TB" if cxr_y[idx] == 1 else "Normal"
        pr = "TB" if pred_c[idx] == 1 else "Normal"
        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(
            f"Shenzhen CXR\nGT: {gt} | Pred: {pr} ({conf_c[idx]*100:.0f}%)\nPrompt JSD: top {100-jsd_pct_cxr[idx]:.0f}%",
            fontsize=9.5,
        )

    for j, v_idx in enumerate(pick_mc):
        orig_idx = valid[v_idx]
        img = Image.open(pad_paths[orig_idx]).convert("RGB").resize((256, 256))
        gt = CLASSES_5[ym[v_idx]]
        pr = CLASSES_5[pred_mc_c[v_idx]]
        axes[2 + j].imshow(img)
        axes[2 + j].axis("off")
        top_pct = max(1, int(round(100 - jsd_pct_mc[v_idx])))
        top_str = "<1%" if (100 - jsd_pct_mc[v_idx]) < 1.0 else f"{top_pct}%"
        axes[2 + j].set_title(
            f"PAD-UFES-20\nGT: {gt} | Pred: {pr} ({conf_mc[v_idx]*100:.0f}%)\nPrompt JSD: top {top_str} (flip {flip_mc[v_idx]*100:.0f}%)",
            fontsize=9.5,
        )

    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/fig4_qualitative.png", dpi=300, bbox_inches="tight")
    fig.savefig("figures/fig4_qualitative.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved figures/fig4_qualitative.png/.pdf")
    print("CXR picks:", [os.path.basename(cxr_paths[i]) for i in pick_cxr])
    print("Derm picks:", [os.path.basename(pad_paths[valid[i]]) for i in pick_mc])


if __name__ == "__main__":
    main()
