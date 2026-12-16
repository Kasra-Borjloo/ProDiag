import torch
import numpy as np
import open_clip
from sklearn.metrics import roc_auc_score
from run_poc import load_cxr_dataset, binary_entropy, compute_aurc, MODEL_ID, DEVICE
from ablate_prompts import load_prompt_groups
from run_derm import load_ham10000, load_pad_ufes, load_derm_prompts, multiclass_entropy
from run_ham5 import load_ham5
from run_upgrade3 import compute_eaurc
from test_fixes import cc_zscore, znorm


def shrinkage_cc(scores, preds, lam):
    zg = znorm(scores)
    zc = cc_zscore(scores, preds)
    return (1.0 - lam) * zg + lam * zc


@torch.no_grad()
def main():
    model, _ = open_clip.create_model_from_pretrained(MODEL_ID)
    tok = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(DEVICE).eval()
    ls = model.logit_scale.exp().item()

    def enc(texts):
        f = model.encode_text(tok(texts).to(DEVICE))
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    tasks = []

    # CXR
    tb_syn = load_prompt_groups("prompts_tb.yaml")["syn+synm"]
    tbn, tbp = enc([p[1] for p in tb_syn]), enc([p[2] for p in tb_syn])
    for ds in ["montgomery", "shenzhen"]:
        _, y = load_cxr_dataset(f"data/cxr/{ds}")
        emb = torch.load(f"cache/biomedclip_{ds}.pt", map_location="cpu", weights_only=True)
        p1 = torch.softmax(torch.stack([emb @ tbn.T, emb @ tbp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
        mp = p1.mean(1)
        pred = (mp >= 0.5).astype(np.int64)
        err = (pred != y).astype(np.int64)
        jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
        tasks.append((ds, err, pred, jsd))

    # HAM10000 Binary
    _, ham_y = load_ham10000()
    ham_emb = torch.load("cache/biomedclip_ham10000.pt", map_location="cpu", weights_only=True)
    bin_groups, mc_groups = load_derm_prompts()
    syn_b = bin_groups["syntactic"]
    pn, pp = enc([x[0] for x in syn_b]), enc([x[1] for x in syn_b])
    p1 = torch.softmax(torch.stack([ham_emb @ pn.T, ham_emb @ pp.T], dim=-1) * ls, dim=-1).numpy()[:, :, 1]
    mp = p1.mean(1)
    pred = (mp >= 0.5).astype(np.int64)
    err = (pred != ham_y).astype(np.int64)
    jsd = binary_entropy(mp) - binary_entropy(p1).mean(1)
    tasks.append(("ham_binary", err, pred, jsd))

    # HAM5 & PAD-UFES 5-Class
    mc_list = mc_groups["syn+synm"]
    mc_txt = enc([t for row in mc_list for t in row]).view(len(mc_list), 5, -1)
    _, ham5_y = load_ham5()
    _, _, pad_y_mc = load_pad_ufes()
    pad_m = pad_y_mc >= 0

    for name, emb, y in [
        ("ham5", torch.load("cache/biomedclip_ham5.pt", map_location="cpu", weights_only=True), ham5_y),
        ("pad_ufes_5class", torch.load("cache/biomedclip_padufes.pt", map_location="cpu", weights_only=True)[pad_m], pad_y_mc[pad_m]),
    ]:
        probs = torch.softmax(torch.einsum("nd,mcd->nmc", emb, mc_txt) * ls, dim=-1).numpy()
        mp = probs.mean(1)
        pred = mp.argmax(1)
        err = (pred != y).astype(np.int64)
        jsd = multiclass_entropy(mp) - multiclass_entropy(probs).mean(1)
        tasks.append((name, err, pred, jsd))

    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    print("=== SHRINKAGE CC-PD (JSD): AUROC / E-AURC ACROSS LAMBDA ===")
    header = f"{'Dataset':<18} | " + " | ".join(f"lam={l:.2f} (AUC/E-A)" for l in lams)
    print(header)
    print("-" * len(header))
    for name, err, pred, jsd in tasks:
        parts = []
        for l in lams:
            sc = shrinkage_cc(jsd, pred, l)
            parts.append(f"{roc_auc_score(err, sc):.3f}/{compute_eaurc(err, sc):.3f}      ")
        print(f"{name:<18} | " + " | ".join(parts))

    # Also check mean AUROC across all 5 datasets for each lambda
    print("\nMean AUROC across all 5 tasks:")
    for l in lams:
        aucs = [roc_auc_score(err, shrinkage_cc(jsd, pred, l)) for _, err, pred, jsd in tasks]
        eaurcs = [compute_eaurc(err, shrinkage_cc(jsd, pred, l)) for _, err, pred, jsd in tasks]
        print(f"  lambda={l:.2f} -> Mean AUROC={np.mean(aucs):.4f} | Mean E-AURC={np.mean(eaurcs):.4f}")


if __name__ == "__main__":
    main()
