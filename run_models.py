import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import open_clip
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import roc_auc_score
from run_poc import load_cxr_dataset, binary_entropy, compute_aurc, DEVICE
from ablate_prompts import load_prompt_groups


@torch.no_grad()
def run_openai_clip():
    print("\n================ OPENAI CLIP (ViT-B-16) ================")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    model = model.to(DEVICE).eval()
    logit_scale = model.logit_scale.exp().item()
    print(f"logit_scale: {logit_scale:.2f}")

    groups = load_prompt_groups("prompts_tb.yaml")
    encoded = {}
    for k, pairs in groups.items():
        t_neg = tokenizer([p[1] for p in pairs]).to(DEVICE)
        t_pos = tokenizer([p[2] for p in pairs]).to(DEVICE)
        fn = model.encode_text(t_neg)
        fp = model.encode_text(t_pos)
        encoded[k] = ((fn / fn.norm(dim=-1, keepdim=True)).cpu(), (fp / fp.norm(dim=-1, keepdim=True)).cpu())

    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(os.path.join("data", "cxr", ds))
        cache_path = f"cache/openaiclip_{ds}.pt"
        if os.path.exists(cache_path):
            img_emb = torch.load(cache_path, map_location="cpu", weights_only=True)
        else:
            feats = []
            for i in tqdm(range(0, len(paths), 32), desc=os.path.basename(cache_path)):
                imgs = [preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + 32]]
                x = torch.stack(imgs).to(DEVICE)
                f = model.encode_image(x)
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
            img_emb = torch.cat(feats, dim=0)
            torch.save(img_emb, cache_path)

        print(f"\n--- OpenAI CLIP on {ds.upper()} (N={len(y)}) ---")
        print(f"{'Group':<12} {'Acc':>6} {'ZS_AUC':>7} | {'MSP':>6} {'Var':>6} {'JSD':>6} | {'AURC_MSP':>8} {'AURC_JSD':>8}")
        for gname, (pn, pp) in encoded.items():
            logits = torch.stack([img_emb @ pn.T, img_emb @ pp.T], dim=-1) * logit_scale
            p1 = torch.softmax(logits, dim=-1).numpy()[:, :, 1]
            mp = p1.mean(1)
            pred = (mp >= 0.5).astype(np.int64)
            err = (pred != y).astype(np.int64)
            msp = 1.0 - np.maximum(mp, 1.0 - mp)
            var = p1.var(1)
            jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
            print(f"{gname:<12} {(pred == y).mean():>6.3f} {roc_auc_score(y, mp):>7.4f} | {roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} | {compute_aurc(err, msp):>8.4f} {compute_aurc(err, jsd):>8.4f}")


@torch.no_grad()
def run_pubmed_clip():
    print("\n================ PUBMEDCLIP (ViT-B-32) ================")
    hf_id = "flaviagiammarino/pubmed-clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(hf_id)
    logit_scale = model.logit_scale.exp().item()
    print(f"logit_scale: {logit_scale:.2f}")

    groups = load_prompt_groups("prompts_tb.yaml")
    encoded = {}
    for k, pairs in groups.items():
        in_neg = processor(text=[p[1] for p in pairs], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        in_pos = processor(text=[p[2] for p in pairs], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        fn = model.get_text_features(**in_neg)
        fp = model.get_text_features(**in_pos)
        if not isinstance(fn, torch.Tensor):
            fn = fn.pooler_output
            fp = fp.pooler_output
        encoded[k] = ((fn / fn.norm(dim=-1, keepdim=True)).cpu(), (fp / fp.norm(dim=-1, keepdim=True)).cpu())

    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(os.path.join("data", "cxr", ds))
        cache_path = f"cache/pubmedclip_{ds}.pt"
        if os.path.exists(cache_path):
            img_emb = torch.load(cache_path, map_location="cpu", weights_only=True)
        else:
            feats = []
            for i in tqdm(range(0, len(paths), 32), desc=os.path.basename(cache_path)):
                imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
                inp = processor(images=imgs, return_tensors="pt").to(DEVICE)
                f = model.get_image_features(**inp)
                if not isinstance(f, torch.Tensor):
                    f = f.pooler_output
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
            img_emb = torch.cat(feats, dim=0)
            torch.save(img_emb, cache_path)

        print(f"\n--- PubMedCLIP on {ds.upper()} (N={len(y)}) ---")
        print(f"{'Group':<12} {'Acc':>6} {'ZS_AUC':>7} | {'MSP':>6} {'Var':>6} {'JSD':>6} | {'AURC_MSP':>8} {'AURC_JSD':>8}")
        for gname, (pn, pp) in encoded.items():
            logits = torch.stack([img_emb @ pn.T, img_emb @ pp.T], dim=-1) * logit_scale
            p1 = torch.softmax(logits, dim=-1).numpy()[:, :, 1]
            mp = p1.mean(1)
            pred = (mp >= 0.5).astype(np.int64)
            err = (pred != y).astype(np.int64)
            msp = 1.0 - np.maximum(mp, 1.0 - mp)
            var = p1.var(1)
            jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
            print(f"{gname:<12} {(pred == y).mean():>6.3f} {roc_auc_score(y, mp):>7.4f} | {roc_auc_score(err, msp):>6.4f} {roc_auc_score(err, var):>6.4f} {roc_auc_score(err, jsd):>6.4f} | {compute_aurc(err, msp):>8.4f} {compute_aurc(err, jsd):>8.4f}")


if __name__ == "__main__":
    run_openai_clip()
    run_pubmed_clip()
