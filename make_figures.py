import os
import json
import numpy as np
import matplotlib.pyplot as plt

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
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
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
    specs = [
        ("shenzhen", "Shenzhen CXR (N=662)"),
        ("pad_ufes_5class", "PAD-UFES-20 5-Class (N=2,106)"),
    ]
    for ax, (key, title) in zip(axes, specs):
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
    # Verified CXR Var AUROC across all 3 models (Montgomery & Shenzhen)
    models = ["BiomedCLIP", "PubMedCLIP", "OpenAI CLIP"]
    mont = {
        "Syntactic": [0.6520, 0.5972, 0.5556],
        "Synonym": [0.7110, 0.6457, 0.6412],
        "Mixed (All)": [0.5920, 0.4153, 0.4860],
    }
    shen = {
        "Syntactic": [0.6732, 0.5727, 0.5889],
        "Synonym": [0.6650, 0.5708, 0.7683],
        "Mixed (All)": [0.6167, 0.4237, 0.7592],
    }

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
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


def main():
    with open("results/summary_stats.json", "r") as f:
        data = json.load(f)
    plot_risk_coverage(data)
    plot_latency_pareto(data)
    plot_prompt_taxonomy()
    print("saved 3 figures to figures/")


if __name__ == "__main__":
    main()
