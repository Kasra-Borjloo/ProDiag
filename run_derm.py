import os
import yaml
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import open_clip
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import roc_auc_score
from run_poc import binary_entropy, compute_aurc, MODEL_ID, DEVICE


def load_ham10000():
    ds = load_dataset("parquet", data_files="data/derm/ham10000/train.parquet", split="train")
    # label 0 = melanoma (malignant=1), label 1 = nevus (benign=0)
    y_bin = (np.array(ds["label"]) == 0).astype(np.int64)
    return ds, y_bin


def load_pad_ufes():
    df = pd.read_csv("data/derm/pad_ufes_20/metadata.csv")
    with open("derm_mapping.yaml", "r") as f:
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
    return paths, np.array(y_bin, dtype=np.int64), np.array(y_mc, dtype=np.int64)


def load_derm_prompts():
    with open("prompts_derm.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    groups = {}
    for cat, items in cfg["prompts"].items():
        groups[cat] = [(x["neg"], x["pos"]) for x in items]
    groups["syn+synm"] = groups["syntactic"] + groups["synonym"]
    groups["all"] = groups["syntactic"] + groups["synonym"] + groups["negation"]

    mc = cfg["multiclass_5"]
    mc_groups = {
        "syntactic": mc["syntactic"],
        "synonym": mc["synonym"],
        "syn+synm": mc["syntactic"] + mc["synonym"],
    }
    return groups, mc_groups


def multiclass_entropy(probs, eps=1e-12):
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def eval_binary_groups(img_emb, y_true, encoded_groups, logit_scale, title):
    print(f"\n--- {title} (N={len(y_true)}, pos={y_true.sum()}) ---")
    print(f"{'Group':<12} {'Acc':>6} {'ZS_AUC':>7} | {'MSP':>6} {'Var':>6} {'JSD':>6} | {'AURC_MSP':>8} {'AURC_JSD':>8}")
    for gname, (pn, pp) in encoded_groups.items():
        logits = torch.stack([img_emb @ pn.T, img_emb @ pp.T], dim=-1) * logit_scale
        p1 = torch.softmax(logits, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != y_true).astype(np.int64)
        msp = 1.0 - np.maximum(mp, 1.0 - mp)
        var = p1.var(1)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        print(f"{gname:<12} {(pred == y_true).mean():>6.3f} {roc_auc_score(y_true, mp):>7.4f} | {roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} | {compute_aurc(err, msp):>8.4f} {compute_aurc(err, jsd):>8.4f}")


def eval_mc5_groups(img_emb, y_mc, encoded_mc, logit_scale, title):
    mask = y_mc >= 0
    emb = img_emb[mask]
    y = y_mc[mask]
    print(f"\n--- {title} [5-Class Multiclass] (N={len(y)}) ---")
    print(f"{'Group':<12} {'Acc':>6} | {'MSP':>6} {'Ent':>6} {'Var':>6} {'JSD':>6} {'Flip':>6} | {'AURC_MSP':>8} {'AURC_JSD':>8}")
    for gname, txt_emb in encoded_mc.items():
        # txt_emb: (M, C, D), emb: (N, D) -> logits: (N, M, C)
        logits = torch.einsum("nd,mcd->nmc", emb, txt_emb) * logit_scale
        probs = torch.softmax(logits, dim=-1).numpy()  # (N, M, C)
        mean_p = probs.mean(axis=1)  # (N, C)
        pred = mean_p.argmax(axis=1)
        err = (pred != y).astype(np.int64)

        msp = 1.0 - mean_p.max(axis=1)
        ent = multiclass_entropy(mean_p)
        var = probs.var(axis=1).mean(axis=1)
        jsd = multiclass_entropy(mean_p) - multiclass_entropy(probs).mean(axis=1)
        flip = (probs.argmax(axis=2) != pred[:, None]).mean(axis=1)
        print(f"{gname:<12} {(pred == y).mean():>6.3f} | {roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, ent):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} {roc_auc_score(err, flip):>6.4f} | {compute_aurc(err, msp):>8.4f} {compute_aurc(err, jsd):>8.4f}")


@torch.no_grad()
def extract_openclip(model, preprocess, items, is_hf, cache_path, batch_size=64):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    feats = []
    n = len(items)
    for i in tqdm(range(0, n, batch_size), desc=os.path.basename(cache_path)):
        if is_hf:
            batch = [preprocess(items[j]["image"].convert("RGB")) for j in range(i, min(i + batch_size, n))]
        else:
            batch = [preprocess(Image.open(p).convert("RGB")) for p in items[i:i + batch_size]]
        x = torch.stack(batch).to(DEVICE)
        f = model.encode_image(x)
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
    feats = torch.cat(feats, dim=0)
    torch.save(feats, cache_path)
    return feats


@torch.no_grad()
def extract_hf_clip(model, processor, items, is_hf, cache_path, batch_size=64):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    feats = []
    n = len(items)
    for i in tqdm(range(0, n, batch_size), desc=os.path.basename(cache_path)):
        if is_hf:
            imgs = [items[j]["image"].convert("RGB") for j in range(i, min(i + batch_size, n))]
        else:
            imgs = [Image.open(p).convert("RGB") for p in items[i:i + batch_size]]
        inp = processor(images=imgs, return_tensors="pt").to(DEVICE)
        f = model.get_image_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
    feats = torch.cat(feats, dim=0)
    torch.save(feats, cache_path)
    return feats


@torch.no_grad()
def run_all():
    ham_ds, ham_y = load_ham10000()
    pad_paths, pad_y_bin, pad_y_mc = load_pad_ufes()
    bin_groups, mc_groups = load_derm_prompts()

    # 1. BiomedCLIP
    print("\n================ BIOMEDCLIP (DERM) ================")
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    enc_bin = {}
    for k, pairs in bin_groups.items():
        fn = model.encode_text(tok([p[0] for p in pairs]).to(DEVICE))
        fp = model.encode_text(tok([p[1] for p in pairs]).to(DEVICE))
        enc_bin[k] = ((fn / fn.norm(dim=-1, keepdim=True)).cpu(), (fp / fp.norm(dim=-1, keepdim=True)).cpu())
    enc_mc = {}
    for k, plist in mc_groups.items():
        flat = [t for row in plist for t in row]
        f = model.encode_text(tok(flat).to(DEVICE))
        f = (f / f.norm(dim=-1, keepdim=True)).cpu().view(len(plist), 5, -1)
        enc_mc[k] = f

    ham_emb = extract_openclip(model, preprocess, ham_ds, True, "cache/biomedclip_ham10000.pt")
    pad_emb = extract_openclip(model, preprocess, pad_paths, False, "cache/biomedclip_padufes.pt")
    eval_binary_groups(ham_emb, ham_y, enc_bin, ls, "BiomedCLIP on HAM10000")
    eval_binary_groups(pad_emb, pad_y_bin, enc_bin, ls, "BiomedCLIP on PAD-UFES-20")
    eval_mc5_groups(pad_emb, pad_y_mc, enc_mc, ls, "BiomedCLIP on PAD-UFES-20")
    del model
    torch.cuda.empty_cache()

    # 2. OpenAI CLIP
    print("\n================ OPENAI CLIP (DERM) ================")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    enc_bin = {}
    for k, pairs in bin_groups.items():
        fn = model.encode_text(tok([p[0] for p in pairs]).to(DEVICE))
        fp = model.encode_text(tok([p[1] for p in pairs]).to(DEVICE))
        enc_bin[k] = ((fn / fn.norm(dim=-1, keepdim=True)).cpu(), (fp / fp.norm(dim=-1, keepdim=True)).cpu())
    enc_mc = {}
    for k, plist in mc_groups.items():
        flat = [t for row in plist for t in row]
        f = model.encode_text(tok(flat).to(DEVICE))
        f = (f / f.norm(dim=-1, keepdim=True)).cpu().view(len(plist), 5, -1)
        enc_mc[k] = f

    ham_emb = extract_openclip(model, preprocess, ham_ds, True, "cache/openaiclip_ham10000.pt")
    pad_emb = extract_openclip(model, preprocess, pad_paths, False, "cache/openaiclip_padufes.pt")
    eval_binary_groups(ham_emb, ham_y, enc_bin, ls, "OpenAI CLIP on HAM10000")
    eval_binary_groups(pad_emb, pad_y_bin, enc_bin, ls, "OpenAI CLIP on PAD-UFES-20")
    eval_mc5_groups(pad_emb, pad_y_mc, enc_mc, ls, "OpenAI CLIP on PAD-UFES-20")
    del model
    torch.cuda.empty_cache()

    # 3. PubMedCLIP
    print("\n================ PUBMEDCLIP (DERM) ================")
    hf_id = "flaviagiammarino/pubmed-clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(hf_id)
    ls = model.logit_scale.exp().item()

    def enc_txt(texts):
        inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        f = model.get_text_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    enc_bin = {k: (enc_txt([p[0] for p in pairs]), enc_txt([p[1] for p in pairs])) for k, pairs in bin_groups.items()}
    enc_mc = {k: enc_txt([t for row in plist for t in row]).view(len(plist), 5, -1) for k, plist in mc_groups.items()}

    ham_emb = extract_hf_clip(model, proc, ham_ds, True, "cache/pubmedclip_ham10000.pt")
    pad_emb = extract_hf_clip(model, proc, pad_paths, False, "cache/pubmedclip_padufes.pt")
    eval_binary_groups(ham_emb, ham_y, enc_bin, ls, "PubMedCLIP on HAM10000")
    eval_binary_groups(pad_emb, pad_y_bin, enc_bin, ls, "PubMedCLIP on PAD-UFES-20")
    eval_mc5_groups(pad_emb, pad_y_mc, enc_mc, ls, "PubMedCLIP on PAD-UFES-20")


if __name__ == "__main__":
    run_all()
