import os
import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import open_clip
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import roc_auc_score
from run_poc import load_cxr_dataset, binary_entropy, compute_aurc, MODEL_ID, DEVICE
from ablate_prompts import load_prompt_groups
from run_derm import load_pad_ufes, load_derm_prompts, multiclass_entropy
from run_ham5 import load_ham5, to_pil
from run_tta import get_tta_transform, K
from test_fixes import cc_zscore, cc_percentile


@torch.no_grad()
def eval_cxr_cc(emb, y, pn, pp, ls, label):
    p1 = torch.softmax(torch.stack([emb @ pn.T, emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    mp = p1.mean(1)
    pred = (mp >= 0.5).astype(np.int64)
    err = (pred != y).astype(np.int64)
    msp = 1.0 - np.maximum(mp, 1.0 - mp)
    var = p1.var(1)
    jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
    vz = cc_zscore(var, pred)
    vp = cc_percentile(var, pred)
    jz = cc_zscore(jsd, pred)
    print(f"{label:<28} | Acc={1-err.mean():.3f} | MSP={roc_auc_score(err, msp):.4f} | Var={roc_auc_score(err, var):.4f} CC-Z={roc_auc_score(err, vz):.4f} CC-P={roc_auc_score(err, vp):.4f} | AURC JSD={compute_aurc(err, jsd):.4f} CC={compute_aurc(err, jz):.4f}")


@torch.no_grad()
def get_tta_batched_openclip(model, paths, mode, cache_path, k=K, img_batch=4):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(42)
    feats = []
    for i in tqdm(range(0, len(paths), img_batch), desc=os.path.basename(cache_path)):
        chunk = paths[i:i + img_batch]
        views = []
        for p in chunk:
            img = base_resize(Image.open(p).convert("RGB"))
            for _ in range(k):
                views.append(tf(img))
        x = torch.stack(views).to(DEVICE)
        f = model.encode_image(x)
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().view(len(chunk), k, -1))
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def get_tta_batched_hf(model, paths, mode, cache_path, k=K, img_batch=4):
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tf = get_tta_transform(mode)
    base_resize = T.Resize(256)
    torch.manual_seed(42)
    feats = []
    for i in tqdm(range(0, len(paths), img_batch), desc=os.path.basename(cache_path)):
        chunk = paths[i:i + img_batch]
        views = []
        for p in chunk:
            img = base_resize(Image.open(p).convert("RGB"))
            for _ in range(k):
                views.append(tf(img))
        x = torch.stack(views).to(DEVICE)
        f = model.get_image_features(pixel_values=x)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().view(len(chunk), k, -1))
    out = torch.cat(feats, dim=0)
    torch.save(out, cache_path)
    return out


def eval_cxr_tta(tta_emb, y, c_neg, c_pos, ls, label):
    s_neg = torch.einsum("nkd,d->nk", tta_emb, c_neg)
    s_pos = torch.einsum("nkd,d->nk", tta_emb, c_pos)
    p1 = torch.softmax(torch.stack([s_neg, s_pos], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    mp = p1.mean(1)
    err = ((mp >= 0.5).astype(np.int64) != y).astype(np.int64)
    msp = 1.0 - np.maximum(mp, 1.0 - mp)
    var = p1.var(1)
    jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
    print(f"  {label:<26} | Acc={1-err.mean():.3f} ZS_AUC={roc_auc_score(y, mp):.4f} | MSP={roc_auc_score(err, msp):.4f} Var={roc_auc_score(err, var):.4f} JSD={roc_auc_score(err, jsd):.4f} | AURC={compute_aurc(err, jsd):.4f}")


@torch.no_grad()
def run_plip():
    print("\n================ 4TH MODEL: PLIP (vinid/plip) ================")
    hf_id = "vinid/plip"
    model = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(hf_id)
    ls = model.logit_scale.exp().item()
    print(f"PLIP logit_scale: {ls:.2f}")

    def enc_txt(texts):
        inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        f = model.get_text_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    # CXR
    tb_groups = load_prompt_groups("prompts_tb.yaml")
    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        cpath = f"cache/plip_{ds}.pt"
        if os.path.exists(cpath):
            emb = torch.load(cpath, map_location="cpu", weights_only=True)
        else:
            feats = []
            for i in tqdm(range(0, len(paths), 32), desc=os.path.basename(cpath)):
                imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
                inp = proc(images=imgs, return_tensors="pt").to(DEVICE)
                f = model.get_image_features(**inp)
                if not isinstance(f, torch.Tensor):
                    f = f.pooler_output
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
            emb = torch.cat(feats, dim=0)
            torch.save(emb, cpath)

        print(f"\n--- PLIP on {ds.upper()} (N={len(y)}) ---")
        for gname in ["syntactic", "synonym", "syn+synm", "all"]:
            pairs = tb_groups[gname]
            eval_cxr_cc(emb, y, enc_txt([p[1] for p in pairs]), enc_txt([p[2] for p in pairs]), ls, f"PLIP {ds} [{gname}]")

    # Derm 5-class: HAM5 and PAD-UFES-20
    _, mc_groups = load_derm_prompts()
    enc_mc = {k: enc_txt([t for row in plist for t in row]).view(len(plist), 5, -1) for k, plist in mc_groups.items()}

    ham_ds, ham_y = load_ham5()
    cpath = "cache/plip_ham5.pt"
    if os.path.exists(cpath):
        ham_emb = torch.load(cpath, map_location="cpu", weights_only=True)
    else:
        feats = []
        for i in tqdm(range(0, len(ham_ds), 64), desc="plip_ham5.pt"):
            imgs = [to_pil(ham_ds[j]["image"]) for j in range(i, min(i + 64, len(ham_ds)))]
            inp = proc(images=imgs, return_tensors="pt").to(DEVICE)
            f = model.get_image_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
        ham_emb = torch.cat(feats, dim=0)
        torch.save(ham_emb, cpath)

    pad_paths, _, pad_y_mc = load_pad_ufes()
    cpath = "cache/plip_padufes.pt"
    if os.path.exists(cpath):
        pad_emb = torch.load(cpath, map_location="cpu", weights_only=True)
    else:
        feats = []
        for i in tqdm(range(0, len(pad_paths), 64), desc="plip_padufes.pt"):
            imgs = [Image.open(p).convert("RGB") for p in pad_paths[i:i + 64]]
            inp = proc(images=imgs, return_tensors="pt").to(DEVICE)
            f = model.get_image_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
        pad_emb = torch.cat(feats, dim=0)
        torch.save(pad_emb, cpath)

    for title, emb, y in [("PLIP HAM5", ham_emb, ham_y), ("PLIP PAD-UFES 5-Class", pad_emb[pad_y_mc >= 0], pad_y_mc[pad_y_mc >= 0])]:
        print(f"\n--- {title} (N={len(y)}) ---")
        for gname, txt in enc_mc.items():
            probs = torch.softmax(torch.einsum("nd,mcd->nmc", emb, txt) * ls, dim=-1).numpy()
            mp = probs.mean(1)
            err = (mp.argmax(1) != y).astype(np.int64)
            msp = 1.0 - mp.max(1)
            var = probs.var(1).mean(1)
            jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
            print(f"  {gname:<10} | Acc={1-err.mean():.3f} | MSP={roc_auc_score(err, msp):.4f} Var={roc_auc_score(err, var):.4f} JSD={roc_auc_score(err, jsd):.4f} | AURC_MSP={compute_aurc(err, msp):.4f} AURC_JSD={compute_aurc(err, jsd):.4f}")

    del model
    torch.cuda.empty_cache()


@torch.no_grad()
def run_remaining_cc_and_tta():
    tb_groups = load_prompt_groups("prompts_tb.yaml")
    syn = tb_groups["syn+synm"]
    with open("prompts_tb.yaml") as f:
        tb_c = yaml.safe_load(f)["canonical"]

    # 1. OpenAI CLIP ViT-B/16 CC-PD + TTA on CXR
    print("\n================ OPENAI CLIP: CC-PD & TTA ON CXR ================")
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc_o(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    pn, pp = enc_o([p[1] for p in syn]), enc_o([p[2] for p in syn])
    cn, cp = enc_o([tb_c["neg"]])[0], enc_o([tb_c["pos"]])[0]
    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/openaiclip_{ds}.pt", map_location="cpu", weights_only=True)
        eval_cxr_cc(emb, y, pn, pp, ls, f"OpenAI CLIP {ds} [syn+synm]")
        for mode in ["standard", "safe"]:
            tta = get_tta_batched_openclip(model, paths, mode, f"cache/openaiclip_tta_{mode}_{ds}.pt")
            eval_cxr_tta(tta, y, cn, cp, ls, f"OpenAI CLIP {ds} {mode.upper()} TTA")
    del model
    torch.cuda.empty_cache()

    # 2. PubMedCLIP CC-PD + TTA on CXR
    print("\n================ PUBMEDCLIP: CC-PD & TTA ON CXR ================")
    hf_id = "flaviagiammarino/pubmed-clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(hf_id).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(hf_id)
    ls = model.logit_scale.exp().item()

    def enc_p(texts):
        inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        f = model.get_text_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    pn, pp = enc_p([p[1] for p in syn]), enc_p([p[2] for p in syn])
    cn, cp = enc_p([tb_c["neg"]])[0], enc_p([tb_c["pos"]])[0]
    for ds in ["montgomery", "shenzhen"]:
        paths, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/pubmedclip_{ds}.pt", map_location="cpu", weights_only=True)
        eval_cxr_cc(emb, y, pn, pp, ls, f"PubMedCLIP {ds} [syn+synm]")
        for mode in ["standard", "safe"]:
            tta = get_tta_batched_hf(model, paths, mode, f"cache/pubmedclip_tta_{mode}_{ds}.pt")
            eval_cxr_tta(tta, y, cn, cp, ls, f"PubMedCLIP {ds} {mode.upper()} TTA")


if __name__ == "__main__":
    run_plip()
    run_remaining_cc_and_tta()
