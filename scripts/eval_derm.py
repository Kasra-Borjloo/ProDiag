import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import open_clip
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import roc_auc_score
from utils import (
    BIOMEDCLIP_ID, PUBMEDCLIP_ID, PLIP_ID, DEVICE, to_pil,
    load_ham_binary, load_ham5, load_pad_ufes, load_derm_prompts,
    binary_entropy, multiclass_entropy, compute_aurc, compute_eaurc,
)


def eval_bin(emb, y, enc_bin, ls, title):
    print(f"\n--- {title} (N={len(y)}, pos={y.sum()}) ---")
    print(f"{'Group':<10} {'Acc':>6} {'ZS_AUC':>7} | {'MSP':>6} {'Var':>6} {'JSD':>6} | {'AURC_MSP':>8} {'AURC_JSD':>8}")
    for gname, (pn, pp) in enc_bin.items():
        p1 = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != y).astype(np.int64)
        msp = 1.0 - np.maximum(mp, 1.0 - mp)
        var = p1.var(1)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        print(f"{gname:<10} {(pred == y).mean():>6.3f} {roc_auc_score(y, mp):>7.4f} | {roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} | {compute_aurc(err, msp):>8.4f} {compute_aurc(err, jsd):>8.4f}")


def eval_mc5(emb, y, enc_mc, ls, title):
    print(f"\n--- {title} [5-Class] (N={len(y)}) ---")
    print(f"{'Group':<10} {'Acc':>6} | {'MSP':>6} {'Var':>6} {'JSD':>6} {'Flip':>6} | {'AURC_JSD':>8} {'E-AURC':>7}")
    for gname, txt in enc_mc.items():
        probs = torch.softmax(torch.einsum("nd,mcd->nmc", emb, txt) * ls, dim=-1).numpy()
        mp = probs.mean(1)
        pred = mp.argmax(1)
        err = (pred != y).astype(np.int64)
        msp = 1.0 - mp.max(1)
        var = probs.var(1).mean(1)
        jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
        flip = (probs.argmax(2) != pred[:, None]).mean(1)
        print(f"{gname:<10} {(pred == y).mean():>6.3f} | {roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} {roc_auc_score(err, flip):>6.4f} | {compute_aurc(err, jsd):>8.4f} {compute_eaurc(err, jsd):>7.4f}")


@torch.no_grad()
def extract_img_emb(encode_fn, items, is_hf, cache_path, batch_size=64):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    feats = []
    n = len(items)
    for i in tqdm(range(0, n, batch_size), desc=os.path.basename(cache_path)):
        imgs = [to_pil(items[j]["image"]) for j in range(i, min(i + batch_size, n))] if is_hf else [Image.open(p).convert("RGB") for p in items[i:i + batch_size]]
        f = encode_fn(imgs)
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def run_model(tag, enc_img_fn, enc_txt_fn, ls, datasets_pack, bin_groups, mc_groups):
    ham_ds, ham_y, ham5_ds, ham5_y, pad_paths, pad_yb, pad_ym, pad_df = datasets_pack
    enc_bin = {k: (enc_txt_fn([p[0] for p in v]), enc_txt_fn([p[1] for p in v])) for k, v in bin_groups.items()}
    enc_mc = {k: enc_txt_fn([t for row in v for t in row]).view(len(v), 5, -1) for k, v in mc_groups.items()}

    if os.path.exists(f"cache/{tag}_ham10000.pt") or tag != "plip":
        ham_emb = extract_img_emb(enc_img_fn, ham_ds, True, f"cache/{tag}_ham10000.pt")
        eval_bin(ham_emb, ham_y, enc_bin, ls, f"{tag} on HAM10000 Binary")

    ham5_emb = extract_img_emb(enc_img_fn, ham5_ds, True, f"cache/{tag}_ham5.pt")
    pad_emb = extract_img_emb(enc_img_fn, pad_paths, False, f"cache/{tag}_padufes.pt")
    eval_mc5(ham5_emb, ham5_y, enc_mc, ls, f"{tag} on HAM10000")
    if tag != "plip":
        eval_bin(pad_emb, pad_yb, enc_bin, ls, f"{tag} on PAD-UFES-20 Binary")
    mask = pad_ym >= 0
    eval_mc5(pad_emb[mask], pad_ym[mask], enc_mc, ls, f"{tag} on PAD-UFES-20")

    if tag == "biomedclip":
        # strict 1-image-per-patient check
        valid_idx = np.where(mask)[0]
        df_v = pad_df.iloc[valid_idx].copy()
        df_v["orig_idx"] = valid_idx
        first_idx = df_v.drop_duplicates(subset=["patient_id"], keep="first")["orig_idx"].values
        eval_mc5(pad_emb[first_idx], pad_ym[first_idx], {"syn+synm": enc_mc["syn+synm"]}, ls, f"{tag} on PAD-UFES-20 (Patient-Level)")


def main():
    _, bin_groups, mc_groups = load_derm_prompts()
    ham_ds, ham_y = load_ham_binary()
    ham5_ds, ham5_y = load_ham5()
    pad_paths, pad_yb, pad_ym, pad_df = load_pad_ufes()
    pack = (ham_ds, ham_y, ham5_ds, ham5_y, pad_paths, pad_yb, pad_ym, pad_df)

    # BiomedCLIP
    m, pp = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    tok = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    m = m.to(DEVICE).eval()
    run_model(
        "biomedclip",
        lambda imgs: m.encode_image(torch.stack([pp(im) for im in imgs]).to(DEVICE)),
        lambda ts: (lambda f: (f / f.norm(dim=-1, keepdim=True)).cpu())(m.encode_text(tok(ts).to(DEVICE))),
        m.logit_scale.exp().item(), pack, bin_groups, mc_groups,
    )
    del m
    torch.cuda.empty_cache()

    # OpenAI CLIP
    m, _, pp = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    m = m.to(DEVICE).eval()
    run_model(
        "openaiclip",
        lambda imgs: m.encode_image(torch.stack([pp(im) for im in imgs]).to(DEVICE)),
        lambda ts: (lambda f: (f / f.norm(dim=-1, keepdim=True)).cpu())(m.encode_text(tok(ts).to(DEVICE))),
        m.logit_scale.exp().item(), pack, bin_groups, mc_groups,
    )
    del m
    torch.cuda.empty_cache()

    # PubMedCLIP & PLIP
    for tag, hf_id in [("pubmedclip", PUBMEDCLIP_ID), ("plip", PLIP_ID)]:
        m = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
        proc = CLIPProcessor.from_pretrained(hf_id)

        def _img(imgs):
            f = m.get_image_features(**proc(images=imgs, return_tensors="pt").to(DEVICE))
            return f if isinstance(f, torch.Tensor) else f.pooler_output

        def _txt(ts):
            f = m.get_text_features(**proc(text=ts, return_tensors="pt", padding=True, truncation=True).to(DEVICE))
            f = f if isinstance(f, torch.Tensor) else f.pooler_output
            return (f / f.norm(dim=-1, keepdim=True)).cpu()

        run_model(tag, _img, _txt, m.logit_scale.exp().item(), pack, bin_groups, mc_groups)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
