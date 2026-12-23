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
        ("montgomery", "Montgomery CXR (N=138)", True),
        ("shenzhen", "Shenzhen CXR (N=662)", True),
        ("pad_ufes_5class", "PAD-UFES-20 5-Class (N=2,106)", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7))
    styles = [
        ("pd_jsd", "Prompt Disagreement (JSD)", "#1f77b4", "-", 2.2),
        ("cc_pd", "CC-PD (Class-Conditioned)", "#9467bd", "-", 2.2),
        ("pd_msp", "MSP (Canonical)", "#7f7f7f", "--", 1.7),
        ("std_tta", "Standard Image-TTA (16x)", "#d62728", "-.", 1.8),
        ("safe_tta", "Constrained Image-TTA (16x)", "#2ca02c", ":", 2.0),
    ]
    for ax, (key, title, has_cc) in zip(axes, panels):
        rc = data["datasets"][key]["rc_curve"]
        for skey, label, color, ls, lw in styles:
            if skey == "cc_pd" and not has_cc:
                continue
            covs, risks = rc[skey]
            ax.plot([c * 100 for c in covs], [r * 100 for r in risks], label=label, color=color, linestyle=ls, linewidth=lw)
        ax.set_title(title)
        ax.set_xlabel("Coverage (%)")
        ax.invert_xaxis()
        if ax is axes[0]:
            ax.set_ylabel("Selective Risk / Error Rate (%)")
    axes[1].legend(frameon=False, fontsize=8.0, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig1_risk_coverage")


def plot_latency_pareto(data):
    lat_pd = 10.44
    lat_tta_fp32 = 59.60
    lat_tta_fp16 = 37.25
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))

    # Left: Shenzhen (fixed canonical)
    ax0 = axes[0]
    sh = data["datasets"]["shenzhen"]["fixed_canonical"]
    pts_sh = [
        ("Prompt JSD (1x FP32)", lat_pd, (sh["pd_jsd"]["auroc"], *sh["pd_jsd"]["ci95"]), "#1f77b4", "o"),
        ("CC-PD (1x + 0.06 ms)", lat_pd + 1.4, (sh["cc_pd_pct_var"]["auroc"], *sh["cc_pd_pct_var"]["ci95"]), "#9467bd", "D"),
        ("Constrained TTA (16x FP16)", lat_tta_fp16, (sh["safe_tta_jsd"]["auroc"], *sh["safe_tta_jsd"]["ci95"]), "#2ca02c", "^"),
        ("Standard TTA (16x FP32)", lat_tta_fp32, (sh["std_tta_jsd"]["auroc"], *sh["std_tta_jsd"]["ci95"]), "#d62728", "s"),
    ]
    for label, x, (m, lo, hi), color, mk in pts_sh:
        ax0.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=color, markersize=7.5, capsize=4, linewidth=1.8, label=label)
    ax0.set_title("Shenzhen CXR (N=662, Fixed Canon.)")
    ax0.set_xlabel("Median Batched Latency (ms / image, RTX 4070 Ti)")
    ax0.set_ylabel("Failure-Detection AUROC (95% CI)")
    ax0.set_xlim(0, 68)
    ax0.set_ylim(0.54, 0.80)
    ax0.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.8, loc="lower right")

    # Right: PAD-UFES-20 5-class (fixed canonical, patient-clustered CI)
    ax1 = axes[1]
    pad = data["datasets"]["pad_ufes_5class"]["fixed_canonical_clustered"]
    pts_pad = [
        ("Prompt JSD (1x FP32)", lat_pd, (pad["pd_jsd"]["auroc"], *pad["pd_jsd"]["ci95"]), "#1f77b4", "o"),
        ("MSP (1x FP32)", lat_pd + 1.6, (pad["msp"]["auroc"], *pad["msp"]["ci95"]), "#7f7f7f", "P"),
        ("Constrained TTA (16x FP16)", lat_tta_fp16, (pad["safe_tta_jsd"]["auroc"], *pad["safe_tta_jsd"]["ci95"]), "#2ca02c", "^"),
        ("Standard TTA (16x FP32)", lat_tta_fp32, (pad["std_tta_jsd"]["auroc"], *pad["std_tta_jsd"]["ci95"]), "#d62728", "s"),
    ]
    for label, x, (m, lo, hi), color, mk in pts_pad:
        ax1.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=color, markersize=7.5, capsize=4, linewidth=1.8, label=label)
    ax1.set_title("PAD-UFES-20 5-Class (1,297 Patients)")
    ax1.set_xlabel("Median Batched Latency (ms / image, RTX 4070 Ti)")
    ax1.set_xlim(0, 68)
    ax1.set_ylim(0.52, 0.75)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.8, loc="upper right")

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


def plot_ccpd_stress(stress):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

    # Left: Batch-size and causal streaming convergence
    ax0 = axes[0]
    bs_keys = [16, 32, 64, 128, 256, 662]
    bs_vals = [stress["shenzhen_batch_ablation"][str(b)]["cc_pct_var_mean"] for b in bs_keys]
    bs_stds = [stress["shenzhen_batch_ablation"][str(b)]["cc_pct_var_std"] for b in bs_keys]
    bz_vals = [stress["shenzhen_batch_ablation"][str(b)]["cc_z_jsd_lam1_mean"] for b in bs_keys]
    bz_stds = [stress["shenzhen_batch_ablation"][str(b)]["cc_z_jsd_lam1_std"] for b in bs_keys]

    w_keys = [32, 64, 128, 256]
    w_vals = [stress["shenzhen_streaming"][str(w)]["lam1_mean"] for w in w_keys]
    w_stds = [stress["shenzhen_streaming"][str(w)]["lam1_std"] for w in w_keys]

    ax0.errorbar(bs_keys, bs_vals, yerr=bs_stds, fmt="-o", color="#9467bd", capsize=3, linewidth=1.8, label="Batch CC-Pct-Var")
    ax0.errorbar(bs_keys, bz_vals, yerr=bz_stds, fmt="-s", color="#1f77b4", capsize=3, linewidth=1.8, label="Batch CC-Z-JSD")
    ax0.errorbar(w_keys, w_vals, yerr=w_stds, fmt="--^", color="#2ca02c", capsize=3, linewidth=1.8, label="Causal Streaming CC-Z-JSD")
    ax0.axhline(0.619, color="#d62728", linestyle=":", linewidth=1.5, label="Raw Prompt JSD (0.619)")
    ax0.set_xscale("log", base=2)
    ax0.set_xticks(bs_keys)
    ax0.set_xticklabels([str(b) for b in bs_keys])
    ax0.set_xlabel("Batch Size B / Rolling Window W")
    ax0.set_ylabel("Failure-Detection AUROC (Shenzhen)")
    ax0.set_title("CC-PD Batch & Streaming Convergence")
    ax0.set_ylim(0.59, 0.76)
    ax0.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=8.0, loc="lower right")

    # Right: Prevalence skew stress test
    ax1 = axes[1]
    prevs = [0.1, 0.3, 0.5, 0.7, 0.9]
    raw_v = [stress["shenzhen_class_skew"][f"{p:.1f}"]["raw_jsd_mean"] for p in prevs]
    cc_v = [stress["shenzhen_class_skew"][f"{p:.1f}"]["cc_z_jsd_mean"] for p in prevs]
    msp_v = [stress["shenzhen_class_skew"][f"{p:.1f}"]["msp_mean"] for p in prevs]
    pcts = [int(p * 100) for p in prevs]

    ax1.plot(pcts, msp_v, "--", color="#7f7f7f", marker="P", linewidth=1.8, label="MSP (Canonical)")
    ax1.plot(pcts, cc_v, "-", color="#9467bd", marker="o", linewidth=2.0, label="CC-Z-JSD")
    ax1.plot(pcts, raw_v, "-.", color="#d62728", marker="s", linewidth=1.8, label="Raw Prompt JSD")
    ax1.axhline(0.5, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax1.set_xticks(pcts)
    ax1.set_xlabel("Target TB Prevalence (%)")
    ax1.set_ylabel("Failure-Detection AUROC (N=200 draws)")
    ax1.set_title("Class-Prevalence Skew Stress Test")
    ax1.set_ylim(0.32, 0.86)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.tight_layout()
    save_fig(fig, "fig5_ccpd_stress")


def main():
    with open("results/summary_stats.json", "r") as f:
        data = json.load(f)
    with open("results/ccpd_stress.json", "r") as f:
        stress = json.load(f)
    plot_risk_coverage(data)
    plot_latency_pareto(data)
    plot_prompt_taxonomy()
    plot_ccpd_stress(stress)
    print("saved updated figures (fig1, fig2, fig3, fig5) to figures/ and paper/figures/")


if __name__ == "__main__":
    main()
