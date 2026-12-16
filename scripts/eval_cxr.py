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
    BIOMEDCLIP_ID, PUBMEDCLIP_ID, PLIP_ID, DEVICE,
    load_cxr_dataset, load_tb_prompts, binary_entropy,
    compute_aurc, compute_eaurc, cc_zscore, cc_percentile,
)


def eval_cxr_groups(img_emb, y, encoded_groups, ls, header):
    print(f"\n--- {header} (N={len(y)}, TB={y.sum()}) ---")
    print(f"{'Group':<10} {'Acc':>6} {'ZS_AUC':>7} | {'MSP':>6} {'Var':>6} {'JSD':>6} {'CC-Var':>7} {'CC-JSD':>7} | {'AURC':>6} {'CC-AURC':>7}")
    for gname, (pn, pp) in encoded_groups.items():
        logits = torch.stack([img_emb @ pn.T, img_emb @ pp.T], dim=-1) * ls
        p1 = torch.softmax(logits, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != y).astype(np.int64)
        msp = 1.0 - np.maximum(mp, 1.0 - mp)
        var = p1.var(1)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        cc_v = cc_percentile(var, pred)
        cc_j = cc_zscore(jsd, pred)
        print(
            f"{gname:<10} {(pred == y).mean():>6.3f} {roc_auc_score(y, mp):>7.4f} | "
            f"{roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} "
            f"{roc_auc_score(err, cc_v):>7.4f} {roc_auc_score(err, cc_j):>7.4f} | "
            f"{compute_aurc(err, jsd):>6.4f} {compute_aurc(err, cc_j):>7.4f}"
        )


@torch.no_grad()
def run_openclip_model(tag, model, preprocess, tokenizer, groups):
    ls = model.logit_scale.exp().item()
    enc = {}
    for k, pairs in groups.items():
        fn = model.encode_text(tokenizer([p[0] for p in pairs]).to(DEVICE))
        fp = model.encode_text(tokenizer([p[1] for p in pairs]).to(DEVICE))
        enc[k] = ((fn / fn.norm(dim=-1, keepdim=True)).cpu(), (fp / fp.norm(dim=-1, keepdim=True)).cpu())

    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        cpath = f"cache/{tag}_{ds}.pt"
        if os.path.exists(cpath):
            emb = torch.load(cpath, map_location="cpu", weights_only=True)
        else:
            os.makedirs("cache", exist_ok=True)
            feats = []
            for i in tqdm(range(0, len(paths), 32), desc=os.path.basename(cpath)):
                imgs = [preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + 32]]
                f = model.encode_image(torch.stack(imgs).to(DEVICE))
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
            emb = torch.cat(feats, dim=0)
            torch.save(emb, cpath)
        eval_cxr_groups(emb, y, enc, ls, f"{tag} on {ds}")


@torch.no_grad()
def run_hf_model(tag, hf_id, groups):
    model = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(hf_id)
    ls = model.logit_scale.exp().item()

    def enc_txt(texts):
        inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        f = model.get_text_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    enc = {k: (enc_txt([p[0] for p in pairs]), enc_txt([p[1] for p in pairs])) for k, pairs in groups.items()}

    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        cpath = f"cache/{tag}_{ds}.pt"
        if os.path.exists(cpath):
            emb = torch.load(cpath, map_location="cpu", weights_only=True)
        else:
            os.makedirs("cache", exist_ok=True)
            feats = []
            for i in tqdm(range(0, len(paths), 32), desc=os.path.basename(cpath)):
                imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
                f = model.get_image_features(**proc(images=imgs, return_tensors="pt").to(DEVICE))
                if not isinstance(f, torch.Tensor):
                    f = f.pooler_output
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
            emb = torch.cat(feats, dim=0)
            torch.save(emb, cpath)
        eval_cxr_groups(emb, y, enc, ls, f"{tag} on {ds}")
    del model
    torch.cuda.empty_cache()


def main():
    _, groups = load_tb_prompts()

    m, pp = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
    run_openclip_model("biomedclip", m.to(DEVICE).eval(), pp, open_clip.get_tokenizer(BIOMEDCLIP_ID), groups)
    del m
    torch.cuda.empty_cache()

    m, _, pp = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    run_openclip_model("openaiclip", m.to(DEVICE).eval(), pp, open_clip.get_tokenizer("ViT-B-16"), groups)
    del m
    torch.cuda.empty_cache()

    run_hf_model("pubmedclip", PUBMEDCLIP_ID, groups)
    run_hf_model("plip", PLIP_ID, groups)


if __name__ == "__main__":
    main()
