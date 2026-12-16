import os
import yaml
import torch
import numpy as np
import open_clip
from sklearn.metrics import roc_auc_score, average_precision_score
from run_poc import load_cxr_dataset, encode_prompt_pairs, binary_entropy, compute_aurc, MODEL_ID, DEVICE


def load_prompt_groups(yaml_path="prompts_tb.yaml"):
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    groups = {}
    for cat, items in cfg["prompts"].items():
        groups[cat] = [(cat, x["neg"], x["pos"]) for x in items]
    groups["syn+synm"] = groups["syntactic"] + groups["synonym"]
    groups["all"] = groups["syntactic"] + groups["synonym"] + groups["negation"]
    return groups


def eval_group(img_emb, y_true, p_neg, p_pos, logit_scale):
    sim_neg = img_emb @ p_neg.T
    sim_pos = img_emb @ p_pos.T
    logits = torch.stack([sim_neg, sim_pos], dim=-1) * logit_scale
    probs = torch.softmax(logits, dim=-1).numpy()
    p1 = probs[:, :, 1]

    mean_p1 = p1.mean(axis=1)
    pred = (mean_p1 >= 0.5).astype(np.int64)
    err = (pred != y_true).astype(np.int64)

    msp = 1.0 - np.maximum(mean_p1, 1.0 - mean_p1)
    var = p1.var(axis=1)
    jsd = binary_entropy(mean_p1) - binary_entropy(p1).mean(axis=1)
    flip = ((p1 >= 0.5).astype(np.int64) != pred[:, None]).mean(axis=1)

    return {
        "acc": (pred == y_true).mean(),
        "zs_auc": roc_auc_score(y_true, mean_p1),
        "msp": roc_auc_score(err, msp),
        "var": roc_auc_score(err, var),
        "jsd": roc_auc_score(err, jsd),
        "flip": roc_auc_score(err, flip),
        "aurc_msp": compute_aurc(err, msp),
        "aurc_jsd": compute_aurc(err, jsd),
    }


def main():
    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    logit_scale = model.logit_scale.exp().item()

    groups = load_prompt_groups("prompts_tb.yaml")
    encoded = {k: encode_prompt_pairs(model, tokenizer, v) for k, v in groups.items()}

    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(os.path.join("data", "cxr", ds))
        img_emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        print(f"\n=== {ds.upper()} (N={len(y)}) ===")
        print(f"{'Group':<12} {'Acc':>6} {'ZS_AUC':>7} | {'MSP':>6} {'Var':>6} {'JSD':>6} {'Flip':>6} | {'AURC_MSP':>8} {'AURC_JSD':>8}")
        for gname, (p_neg, p_pos) in encoded.items():
            r = eval_group(img_emb, y, p_neg, p_pos, logit_scale)
            print(f"{gname:<12} {r['acc']:>6.3f} {r['zs_auc']:>7.4f} | {r['msp']:>6.4f} {r['var']:>6.4f} {r['jsd']:>6.4f} {r['flip']:>6.4f} | {r['aurc_msp']:>8.4f} {r['aurc_jsd']:>8.4f}")


if __name__ == "__main__":
    main()
