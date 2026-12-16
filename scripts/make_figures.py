import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import rankdata
import open_clip
from utils import (
    BIOMEDCLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy,
)

CLASSES_5 = ["MEL", "NV", "BCC", "AK", "BKL"]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 150,
})


def save_fig(fig, name):
    os.makedirs("figures", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"paper/figures/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_risk_coverage(data):
    panels = [
        ("montgomery", "Montgomery CXR (N=138)"),
        ("shenzhen", "Shenzhen CXR (N=662)"),
        ("pad_ufes_5class", "PAD-UFES-20 5-Class (N=2,106)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    styles = [
        ("pd_jsd", "Prompt Disagreement (JSD)", "#1f77b4", "-", 2.2),
        ("pd_msp", "MSP (Ensemble Mean)", "#7f7f7f", "--", 1.6),
        ("std_tta", "Standard Image-TTA (16x)", "#d62728", "-.", 1.8),
        ("safe_tta", "Safe Image-TTA (16x)", "#2ca02c", ":", 2.0),
    ]
    for ax, (key, title) in zip(axes, panels):
        rc = data["datasets"][key]["rc_curve"]
        for skey, label, color, ls, lw in styles:
            covs, risks = rc[skey]
            ax.plot([c * 100 for c in covs], [r * 100 for r in risks], label=label, color=color, linestyle=ls, linewidth=lw)
        ax.set_title(title)
        ax.set_xlabel("Coverage (%)")
        ax.invert_xaxis()
        if ax is axes[0]:
            ax.set_ylabel("Selective Risk / Error Rate (%)")
    axes[2].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig1_risk_coverage")


def plot_latency_pareto(data):
    lat_pd = data["latency"]["prompt_disagreement_ms"]
    lat_tta = data["latency"]["image_tta_16x_ms"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, (key, title) in zip(axes, [("shenzhen", "Shenzhen CXR (N=662)"), ("pad_ufes_5class", "PAD-UFES-20 5-Class (N=2,106)")]):
        d = data["datasets"][key]
        pts = [
            ("Prompt Disagreement\n(JSD, 1x pass)", lat_pd, d["pd_jsd_ci"], "#1f77b4", "o"),
            ("Standard TTA\n(16x views)", lat_tta, d["std_tta_jsd_ci"], "#d62728", "s"),
            ("Safe TTA\n(16x views)", lat_tta + 1.2, d["safe_tta_jsd_ci"], "#2ca02c", "^"),
        ]
        for label, x, (m, lo, hi), color, mk in pts:
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=color, markersize=8, capsize=4, linewidth=1.8, label=label)
        ax.set_title(title)
        ax.set_xlabel("Inference Latency (ms / image, batch=1)")
        ax.set_xlim(0, 54)
        ax.set_ylim(0.55, 0.78)
        if ax is axes[0]:
            ax.set_ylabel("Failure-Detection AUROC (95% CI)")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig2_latency_pareto")


def plot_prompt_taxonomy():
    models = ["BiomedCLIP", "PubMedCLIP", "PLIP", "OpenAI CLIP"]
    mont = {
        "Syntactic": [0.6520, 0.5972, 0.4689, 0.5556],
        "Synonym": [0.7110, 0.6457, 0.6560, 0.6412],
        "Mixed (All)": [0.5920, 0.4153, 0.5512, 0.4860],
    }
    shen = {
        "Syntactic": [0.6732, 0.5727, 0.5072, 0.5889],
        "Synonym": [0.6650, 0.5708, 0.5965, 0.7683],
        "Mixed (All)": [0.6167, 0.4237, 0.4684, 0.7592],
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True)
    x = np.arange(len(models))
    w = 0.25
    colors = {"Syntactic": "#4c78a8", "Synonym": "#2ca02c", "Mixed (All)": "#d62728"}
    for ax, vals, title in zip(axes, [mont, shen], ["Montgomery CXR (N=138)", "Shenzhen CXR (N=662)"]):
        for idx, (cat, arr) in enumerate(vals.items()):
            ax.bar(x + (idx - 1) * w, arr, width=w, label=cat, color=colors[cat], alpha=0.9)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_title(title)
        ax.set_ylim(0.35, 0.85)
    axes[0].set_ylabel("Failure-Detection AUROC (Prompt Var)")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig3_prompt_taxonomy")


@torch.no_grad()
def plot_qualitative():
    model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    cxr_paths, cxr_y = load_cxr_dataset("data/cxr/shenzhen")
    cxr_emb = torch.load("cache/biomedclip_shenzhen.pt", map_location="cpu", weights_only=True)
    tb_c, tb_g = load_tb_prompts()
    cn, cp = enc([tb_c["neg"]])[0], enc([tb_c["pos"]])[0]
    p_c = torch.softmax(torch.stack([cxr_emb @ cn, cxr_emb @ cp], dim=-1) * ls, dim=-1).numpy()[:, 1]
    pred_c = (p_c >= 0.5).astype(int)
    conf_c = np.maximum(p_c, 1.0 - p_c)

    pn, pp = enc([x[0] for x in tb_g["syn+synm"]]), enc([x[1] for x in tb_g["syn+synm"]])
    p1_pd = torch.softmax(torch.stack([cxr_emb @ pn.T, cxr_emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    jsd_pct_cxr = rankdata(binary_entropy(p1_pd.mean(1)) - binary_entropy(p1_pd).mean(1)) / len(cxr_y) * 100.0
    cand_cxr = np.where((pred_c != cxr_y) & (conf_c > 0.80) & (jsd_pct_cxr > 85.0))[0]
    pick_cxr = cand_cxr[np.argsort(-(conf_c[cand_cxr] + jsd_pct_cxr[cand_cxr] / 100.0))][:2]

    pad_paths, _, pad_ym, _ = load_pad_ufes()
    valid = np.where(pad_ym >= 0)[0]
    ym = pad_ym[valid]
    pad_emb = torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[valid]
    _, _, mc_g = load_derm_prompts()
    mc_list = mc_g["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)

    p_mc_c = torch.softmax((pad_emb @ mc_txt[0].T) * ls, dim=-1).numpy()
    pred_mc = p_mc_c.argmax(1)
    conf_mc = p_mc_c.max(1)
    probs_mc = torch.softmax(torch.einsum("nd,mcd->nmc", pad_emb, mc_txt) * ls, dim=-1).numpy()
    jsd_pct_mc = rankdata(multiclass_entropy(probs_mc.mean(1)) - multiclass_entropy(probs_mc).mean(1)) / len(ym) * 100.0
    flip_mc = (probs_mc.argmax(2) != pred_mc[:, None]).mean(1)
    cand_mc = np.where((pred_mc != ym) & (conf_mc > 0.75) & (jsd_pct_mc > 85.0))[0]
    pick_mc = cand_mc[np.argsort(-(conf_mc[cand_mc] + jsd_pct_mc[cand_mc] / 100.0))][:2]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6))
    for i, idx in enumerate(pick_cxr):
        axes[i].imshow(Image.open(cxr_paths[idx]).convert("RGB").resize((256, 256)))
        axes[i].axis("off")
        axes[i].set_title(
            f"Shenzhen CXR\nGT: {'TB' if cxr_y[idx] else 'Normal'} | Pred: {'TB' if pred_c[idx] else 'Normal'} ({conf_c[idx]*100:.0f}%)\nPrompt JSD: top {100-jsd_pct_cxr[idx]:.0f}%",
            fontsize=9.5,
        )
    for j, vi in enumerate(pick_mc):
        axes[2 + j].imshow(Image.open(pad_paths[valid[vi]]).convert("RGB").resize((256, 256)))
        axes[2 + j].axis("off")
        rem = 100.0 - jsd_pct_mc[vi]
        top_str = "<1%" if rem < 1.0 else f"{int(round(rem))}%"
        axes[2 + j].set_title(
            f"PAD-UFES-20\nGT: {CLASSES_5[ym[vi]]} | Pred: {CLASSES_5[pred_mc[vi]]} ({conf_mc[vi]*100:.0f}%)\nPrompt JSD: top {top_str} (flip {flip_mc[vi]*100:.0f}%)",
            fontsize=9.5,
        )
    fig.tight_layout()
    save_fig(fig, "fig4_qualitative")


def main():
    with open("results/summary_stats.json", "r") as f:
        data = json.load(f)
    plot_risk_coverage(data)
    plot_latency_pareto(data)
    plot_prompt_taxonomy()
    plot_qualitative()
    print("saved all 4 figures to figures/ and paper/figures/")


if __name__ == "__main__":
    main()
