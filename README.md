# ProDiag

Label-free failure detection in medical Vision-Language Models (BiomedCLIP, PubMedCLIP, OpenAI CLIP) under cross-hospital and cross-device domain shifts using zero-cost Prompt Disagreement.

## Overview

Instead of running $K$ augmented image copies through the vision encoder (Image-TTA), we cache text embeddings for a curated set of semantically equivalent clinical prompts once before deployment and measure cross-prompt disagreement (probability variance, Jensen-Shannon divergence, and prediction flip rate) from a single vision encoder forward pass.

We evaluate across two imaging modalities and four public datasets:
- **Chest X-Ray (Tuberculosis):** Montgomery County CXR (USA, $N=138$) and Shenzhen Hospital CXR (China, $N=662$)
- **Dermatology (Skin Lesions):** HAM10000 ($N=7{,}818$, dermoscopy) and PAD-UFES-20 ($N=2{,}298$ binary / $N=2{,}106$ 5-class, smartphone clinical photos)

## Key Results (BiomedCLIP, RTX 4070 Ti)

- **Latency (batch=1):** Prompt Disagreement runs in **9.17 ms/image** (759.7 MB peak VRAM) vs. **44.21 ms/image** (870.4 MB) for 16x Image-TTA (**4.82x speedup**).
- **PAD-UFES-20 (5-Class, $N=2{,}106$):** Prompt Disagreement (JSD) achieves **0.6702 AUROC** [0.6469, 0.6913] and **0.3319 AURC**, outperforming both Standard 16x Image-TTA (0.6156 AUROC, DeLong $p = 4.1 \times 10^{-12}$) and Clinically-Safe 16x Image-TTA (0.6354 AUROC, DeLong $p = 3.7 \times 10^{-8}$; 0.4143 AURC).
- **Shenzhen CXR ($N=662$):** Homogeneous syntactic/synonym Prompt Disagreement (0.660–0.673 Var AUROC) matches or exceeds Standard 16x Image-TTA (0.665 Var AUROC) without degrading diagnostic AUROC (Standard TTA drops zero-shot AUROC from 0.872 to 0.819). Removing destructive transforms (Safe TTA) improves CXR failure detection (0.704 JSD AUROC on Shenzhen, 0.796 on Montgomery) at 4.82x higher latency.
- **Prompt Taxonomy:** Mixing negation prompts with syntactic/synonym prompts degrades failure-detection AUROC by 0.06–0.24 across all three models due to negation collapse in CLIP text encoders.

## Reproducing Experiments

```bash
pip install torch torchvision open_clip_torch transformers timm datasets pyarrow scikit-learn scipy matplotlib pyyaml tqdm

# 1. Chest X-Ray (Montgomery & Shenzhen)
python download_cxr.py
python run_poc.py
python ablate_prompts.py
python run_tta.py
python run_models.py

# 2. Dermatology (HAM10000 & PAD-UFES-20)
python download_derm.py
python run_derm.py
python run_derm_tta.py

# 3. Statistical tests (bootstrap 95% CI, DeLong, M-ablation) & figures
python run_stats.py
python make_figures.py
```

## Repository Structure

- `prompts_tb.yaml`, `prompts_derm.yaml`, `derm_mapping.yaml` — Clinical prompt ensembles and dataset label mappings
- `download_cxr.py`, `download_derm.py` — Dataset download scripts
- `run_poc.py`, `ablate_prompts.py`, `run_models.py`, `run_tta.py` — CXR evaluation, prompt taxonomy ablation, and Image-TTA/latency benchmarks
- `run_derm.py`, `run_derm_tta.py` — Dermatology binary and 5-class evaluation and Image-TTA
- `run_stats.py`, `make_figures.py` — Paired bootstrap CIs, DeLong tests, $M$-ablation, and figure generation (`figures/`)
