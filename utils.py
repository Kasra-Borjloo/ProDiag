import os
import io
import glob
import yaml
import torch
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, roc_curve

BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
PUBMEDCLIP_ID = "flaviagiammarino/pubmed-clip-vit-base-patch32"
PLIP_ID = "vinid/plip"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DX_TO_5 = {
    "melanoma": 0,
    "melanocytic_Nevi": 1,
    "basal_cell_carcinoma": 2,
    "actinic_keratoses": 3,
    "benign_keratosis-like_lesions": 4,
}


def to_pil(x):
    if isinstance(x, dict):
        return Image.open(io.BytesIO(x["bytes"])).convert("RGB")
    return x.convert("RGB")


def load_cxr_dataset(root_dir):
    pngs = sorted(glob.glob(os.path.join(root_dir, "**", "CXR_png", "*.png"), recursive=True))
    paths, labels = [], []
    for p in pngs:
        stem = os.path.splitext(os.path.basename(p))[0]
        labels.append(int(stem.split("_")[-1]))
        paths.append(p)
    return paths, np.array(labels, dtype=np.int64)


def load_ham_binary():
    ds = load_dataset("parquet", data_files="data/derm/ham10000/train.parquet", split="train")
    y_bin = (np.array(ds["label"]) == 0).astype(np.int64)
    return ds, y_bin


def load_ham5():
    ds = load_dataset("parquet", data_files="data/derm/ham10000_7class/test.parquet", split="train")
    keep = [i for i, d in enumerate(ds["dx"]) if d in DX_TO_5]
    sub = ds.select(keep)
    y = np.array([DX_TO_5[d] for d in sub["dx"]], dtype=np.int64)
    return sub, y


def load_pad_ufes():
    df = pd.read_csv("data/derm/pad_ufes_20/metadata.csv")
    with open("configs/derm_mapping.yaml", "r") as f:
        m = yaml.safe_load(f)
    bin_map = m["binary"]["pad_ufes_20"]
    mc_map = m["shared_5class"]["pad_ufes_20"]
    paths, y_bin, y_mc = [], [], []
    for _, row in df.iterrows():
        stem = os.path.splitext(row["img_id"])[0]
        p = os.path.join("data", "derm", "pad_ufes_20", "images", stem + ".jpg")
        if not os.path.exists(p):
            p = os.path.join("data", "derm", "pad_ufes_20", "images", row["img_id"])
        paths.append(p)
        diag = row["diagnostic"]
        y_bin.append(bin_map[diag])
        y_mc.append(mc_map.get(diag, -1))
    return paths, np.array(y_bin, dtype=np.int64), np.array(y_mc, dtype=np.int64), df


def load_tb_prompts(yaml_path="configs/prompts_tb.yaml"):
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    groups = {cat: [(x["neg"], x["pos"]) for x in items] for cat, items in cfg["prompts"].items()}
    groups["syn+synm"] = groups["syntactic"] + groups["synonym"]
    groups["all"] = groups["syntactic"] + groups["synonym"] + groups["negation"]
    return cfg["canonical"], groups


def load_derm_prompts(yaml_path="configs/prompts_derm.yaml"):
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    bin_groups = {cat: [(x["neg"], x["pos"]) for x in items] for cat, items in cfg["prompts"].items()}
    bin_groups["syn+synm"] = bin_groups["syntactic"] + bin_groups["synonym"]
    bin_groups["all"] = bin_groups["syntactic"] + bin_groups["synonym"] + bin_groups["negation"]
    mc = cfg["multiclass_5"]
    mc_groups = {
        "syntactic": mc["syntactic"],
        "synonym": mc["synonym"],
        "syn+synm": mc["syntactic"] + mc["synonym"],
    }
    return cfg["canonical"], bin_groups, mc_groups


def binary_entropy(p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def multiclass_entropy(probs, eps=1e-12):
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def compute_aurc(errors, scores):
    # tie-safe expected AURC
    _, inv = np.unique(scores, return_inverse=True)
    counts = np.bincount(inv)
    err_sums = np.bincount(inv, weights=errors)
    expanded = np.repeat(err_sums / counts, counts)
    risks = np.cumsum(expanded) / np.arange(1, len(expanded) + 1)
    return float(np.mean(risks))


def compute_eaurc(errors, scores):
    return float(compute_aurc(errors, scores) - compute_aurc(errors, errors.astype(np.float64)))


def compute_fpr95(errors, scores):
    fpr, tpr, _ = roc_curve(errors, scores)
    idx = min(int(np.searchsorted(tpr, 0.95, side="left")), len(fpr) - 1)
    return float(fpr[idx])


def znorm(x):
    return (x - x.mean()) / (x.std() + 1e-8)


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
            out[m] = stats.rankdata(scores[m]) / m.sum()
    return out


def shrinkage_cc(scores, preds, lam):
    return (1.0 - lam) * znorm(scores) + lam * cc_zscore(scores, preds)


def bootstrap_ci(errors, scores, metric_fn, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(errors)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        e_b = errors[idx]
        if e_b.min() == e_b.max():
            continue
        vals.append(metric_fn(e_b, scores[idx]))
    vals = np.array(vals)
    return float(metric_fn(errors, scores)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cluster_bootstrap_ci(errors, scores, cluster_ids, metric_fn, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    cluster_ids = np.asarray(cluster_ids)
    uniq = np.unique(cluster_ids)
    groups = [np.where(cluster_ids == u)[0] for u in uniq]
    k = len(groups)
    vals = []
    for _ in range(n_boot):
        chosen = rng.integers(0, k, size=k)
        idx = np.concatenate([groups[c] for c in chosen])
        e_b = errors[idx]
        if e_b.min() == e_b.max():
            continue
        vals.append(metric_fn(e_b, scores[idx]))
    vals = np.array(vals)
    return float(metric_fn(errors, scores)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cluster_bootstrap_diff_p(errors, s1, s2, cluster_ids, metric_fn, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    cluster_ids = np.asarray(cluster_ids)
    uniq = np.unique(cluster_ids)
    groups = [np.where(cluster_ids == u)[0] for u in uniq]
    k = len(groups)
    obs = float(metric_fn(errors, s1) - metric_fn(errors, s2))
    diffs = []
    for _ in range(n_boot):
        chosen = rng.integers(0, k, size=k)
        idx = np.concatenate([groups[c] for c in chosen])
        e_b = errors[idx]
        if e_b.min() == e_b.max():
            continue
        diffs.append(metric_fn(e_b, s1[idx]) - metric_fn(e_b, s2[idx]))
    diffs = np.array(diffs)
    se = float(np.std(diffs, ddof=1))
    if se <= 1e-12:
        return obs, 1.0, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_val = float(2.0 * stats.norm.sf(abs(obs / se)))
    return obs, p_val, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def delong_p_value(errors, s1, s2):
    def _delong_parts(y, pred):
        pos = pred[y == 1]
        neg = pred[y == 0]
        m, n = len(pos), len(neg)
        all_p = np.concatenate([pos, neg])
        tx, ty, tz = stats.rankdata(pos), stats.rankdata(neg), stats.rankdata(all_p)
        v10 = (tz[:m] - tx) / n
        v01 = 1.0 - (tz[m:] - ty) / m
        return float(np.mean(v10)), v10, v01

    a1, v10_1, v01_1 = _delong_parts(errors, s1)
    a2, v10_2, v01_2 = _delong_parts(errors, s2)
    m, n = len(v10_1), len(v01_1)
    cov = np.cov(v10_1, v10_2, ddof=1) / m + np.cov(v01_1, v01_2, ddof=1) / n
    var_diff = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var_diff <= 1e-12:
        return 1.0
    return float(2.0 * stats.norm.sf(abs((a1 - a2) / np.sqrt(var_diff))))


def holm_bonferroni(p_dict):
    """Apply Holm-Bonferroni step-down correction to a dict of {name: raw_p}."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return {k: adj[k] for k in p_dict}
