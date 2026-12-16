import os
import glob
import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import open_clip
from sklearn.metrics import roc_auc_score, average_precision_score

MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_cxr_dataset(root_dir):
    pngs = sorted(glob.glob(os.path.join(root_dir, "**", "CXR_png", "*.png"), recursive=True))
    paths, labels = [], []
    for p in pngs:
        stem = os.path.splitext(os.path.basename(p))[0]
        lbl = int(stem.split("_")[-1])
        paths.append(p)
        labels.append(lbl)
    return paths, np.array(labels, dtype=np.int64)


def load_prompts(yaml_path="prompts_tb.yaml"):
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    canon = cfg["canonical"]
    pairs = []
    for cat, items in cfg["prompts"].items():
        for item in items:
            pairs.append((cat, item["neg"], item["pos"]))
    return canon, pairs


@torch.no_grad()
def get_image_embeddings(model, preprocess, paths, cache_path, batch_size=32):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    feats = []
    for i in tqdm(range(0, len(paths), batch_size), desc=os.path.basename(cache_path)):
        batch_imgs = [preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]]
        x = torch.stack(batch_imgs).to(DEVICE)
        f = model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.cpu())

    feats = torch.cat(feats, dim=0)
    torch.save(feats, cache_path)
    return feats


@torch.no_grad()
def encode_prompt_pairs(model, tokenizer, pairs):
    neg_texts = [p[1] for p in pairs]
    pos_texts = [p[2] for p in pairs]

    t_neg = tokenizer(neg_texts).to(DEVICE)
    t_pos = tokenizer(pos_texts).to(DEVICE)

    f_neg = model.encode_text(t_neg)
    f_pos = model.encode_text(t_pos)
    f_neg = (f_neg / f_neg.norm(dim=-1, keepdim=True)).cpu()
    f_pos = (f_pos / f_pos.norm(dim=-1, keepdim=True)).cpu()
    return f_neg, f_pos


def binary_entropy(p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def compute_aurc(errors, scores):
    # tie-safe expected AURC: average error within identical score groups
    uniq, inv = np.unique(scores, return_inverse=True)
    counts = np.bincount(inv)
    err_sums = np.bincount(inv, weights=errors)
    mean_err = err_sums / counts

    expanded = np.repeat(mean_err, counts)
    n = len(expanded)
    risks = np.cumsum(expanded) / np.arange(1, n + 1)
    return float(np.mean(risks))


def eval_scores(name, errors, scores_dict):
    print(f"\n--- {name} (error rate: {errors.mean():.3f}, n={len(errors)}) ---")
    print(f"{'Method':<18} {'AUROC':>8} {'AUPRC':>8} {'AURC':>8}")
    for method, s in scores_dict.items():
        auroc = roc_auc_score(errors, s)
        auprc = average_precision_score(errors, s)
        aurc = compute_aurc(errors, s)
        print(f"{method:<18} {auroc:>8.4f} {auprc:>8.4f} {aurc:>8.4f}")


def evaluate_dataset(ds_name, ds_dir, model, preprocess, tokenizer, canon, pairs, logit_scale):
    paths, y_true = load_cxr_dataset(ds_dir)
    if len(paths) == 0:
        print(f"no images found in {ds_dir}")
        return

    img_emb = get_image_embeddings(model, preprocess, paths, f"cache/biomedclip_{ds_name}.pt")

    c_neg, c_pos = encode_prompt_pairs(model, tokenizer, [("canon", canon["neg"], canon["pos"])])
    p_neg, p_pos = encode_prompt_pairs(model, tokenizer, pairs)

    # canonical prompt logits: (N, 2)
    c_logits = torch.stack([(img_emb @ c_neg[0]), (img_emb @ c_pos[0])], dim=-1) * logit_scale
    c_probs = torch.softmax(c_logits, dim=-1).numpy()
    c_pred = c_probs.argmax(axis=1)
    c_err = (c_pred != y_true).astype(np.int64)

    # ensemble prompt logits: (N, M, 2)
    sim_neg = img_emb @ p_neg.T
    sim_pos = img_emb @ p_pos.T
    ens_logits = torch.stack([sim_neg, sim_pos], dim=-1) * logit_scale
    ens_probs = torch.softmax(ens_logits, dim=-1).numpy()  # (N, M, 2)
    p1_all = ens_probs[:, :, 1]  # (N, M)

    mean_p1 = p1_all.mean(axis=1)
    ens_pred = (mean_p1 >= 0.5).astype(np.int64)
    ens_err = (ens_pred != y_true).astype(np.int64)

    print(f"\n================ {ds_name.upper()} (N={len(y_true)}, TB={y_true.sum()}) ================")
    print(f"Zero-shot Canonical -> Acc: {(c_pred == y_true).mean():.4f}, AUROC: {roc_auc_score(y_true, c_probs[:, 1]):.4f}")
    print(f"Zero-shot Ensemble  -> Acc: {(ens_pred == y_true).mean():.4f}, AUROC: {roc_auc_score(y_true, mean_p1):.4f}")

    # baselines (from canonical)
    msp_c = 1.0 - c_probs.max(axis=1)
    ent_c = binary_entropy(c_probs[:, 1])
    energy_c = -torch.logsumexp(c_logits, dim=-1).numpy()

    # baselines (from ensemble mean)
    msp_e = 1.0 - np.maximum(mean_p1, 1.0 - mean_p1)
    ent_e = binary_entropy(mean_p1)

    # prompt disagreement metrics
    prob_var = p1_all.var(axis=1)
    prob_std = p1_all.std(axis=1)
    jsd = binary_entropy(mean_p1) - binary_entropy(p1_all).mean(axis=1)
    prompt_preds = (p1_all >= 0.5).astype(np.int64)
    flip_rate_c = (prompt_preds != c_pred[:, None]).mean(axis=1)
    flip_rate_e = (prompt_preds != ens_pred[:, None]).mean(axis=1)

    # simple z-score hybrid
    def znorm(x):
        return (x - x.mean()) / (x.std() + 1e-8)

    eval_scores("Failure of Canonical Prompt", c_err, {
        "MSP": msp_c,
        "Entropy": ent_c,
        "Energy": energy_c,
        "Prompt Var": prob_var,
        "Prompt JSD": jsd,
        "Flip Rate": flip_rate_c,
        "MSP + JSD": znorm(msp_c) + znorm(jsd),
    })

    eval_scores("Failure of Ensemble Mean", ens_err, {
        "MSP (mean)": msp_e,
        "Entropy (mean)": ent_e,
        "Prompt Var": prob_var,
        "Prompt Std": prob_std,
        "Prompt JSD": jsd,
        "Flip Rate": flip_rate_e,
        "MSP + JSD": znorm(msp_e) + znorm(jsd),
    })


def main():
    print(f"loading BiomedCLIP on {DEVICE}...")
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()

    logit_scale = model.logit_scale.exp().item()
    print(f"logit_scale: {logit_scale:.2f}")

    canon, pairs = load_prompts("prompts_tb.yaml")
    print(f"loaded {len(pairs)} prompt pairs")

    for name in ["montgomery", "shenzhen"]:
        evaluate_dataset(name, os.path.join("data", "cxr", name), model, preprocess, tokenizer, canon, pairs, logit_scale)


if __name__ == "__main__":
    main()
