# ProDiag

Label-free failure detection in medical Vision-Language Models (`BiomedCLIP`, `PubMedCLIP`, `PLIP`, `OpenAI CLIP`) under cross-hospital and cross-device domain shifts using zero-cost Prompt Disagreement and label-free Class-Conditioned Prompt Disagreement (CC-PD).

## Overview

Instead of running $K$ augmented image copies through the vision encoder (Image-TTA), we cache text embeddings for a curated set of semantically equivalent clinical prompts once before deployment and measure cross-prompt disagreement (probability variance, Jensen-Shannon divergence, and label flip rate) from a single vision-encoder pass.

We evaluate across two imaging modalities and four public datasets:
- **Chest X-Ray (Tuberculosis):** Montgomery County CXR (USA, $N=138$) and Shenzhen Hospital CXR (China, $N=662$)
- **Dermatology (Skin Lesions):** HAM10000 dermoscopy ($N=7{,}818$ binary; $N=1{,}253$ 5-class) and PAD-UFES-20 smartphone photos ($N=2{,}298$ binary; $N=2{,}106$ 5-class; $N=1{,}297$ patient-deduplicated)

## Key Results (BiomedCLIP, RTX 4070 Ti)

- **Latency (batch=1):** Prompt Disagreement runs in **9.17 ms/image** (759.7 MB peak VRAM) vs. **44.21 ms/image** (870.4 MB) for 16x Image-TTA (**4.82x speedup**).
- **PAD-UFES-20 (5-Class, $N=2{,}106$):** Prompt Disagreement (JSD) achieves **0.670 AUROC** [0.647, 0.691], **0.332 AURC**, and **0.199 E-AURC**, significantly outperforming both Standard 16x Image-TTA (0.616 AUROC, DeLong $p = 4.1 \times 10^{-12}$) and Clinically-Safe 16x Image-TTA (0.635 AUROC, DeLong $p = 3.7 \times 10^{-8}$; 0.234 E-AURC). Gains hold identically on patient-level deduplicated evaluation ($N=1{,}297$: 0.661 vs. 0.624).
- **Shenzhen CXR ($N=662$):** Label-free **Class-Conditioned Prompt Disagreement (CC-PD)** reaches **0.740 AUROC** (Pct-Var), **0.209 AURC**, **0.134 E-AURC**, and **0.778 FPR@95%TPR**, surpassing MSP (0.689 AUROC), 3-seed Standard 16x TTA (0.651 ± 0.012), and 3-seed Safe 16x TTA (0.706 ± 0.012) at 4.82x lower latency.
- **Prompt Taxonomy:** Mixing negation prompts with syntactic/synonym prompts degrades failure-detection AUROC by 0.06–0.23 across all four VLMs (`BiomedCLIP`, `PubMedCLIP`, `PLIP`, `OpenAI CLIP`) due to negation collapse.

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
python run_ham5.py

# 3. 4th VLM (PLIP), complete TTA/CC-PD matrix, E-AURC/FPR95, 3-seed TTA, shrinkage CC-PD
python run_upgrade2.py
python run_upgrade3.py
python run_upgrade4.py

# 4. Deep failure-mode diagnosis, bootstrap/DeLong stats, and figures
python analyze_deep.py
python test_fixes.py
python run_stats.py
python make_figures.py
python make_qualitative.py
```

## Paper

The standalone LaTeX manuscript (`paper/main.tex`, `paper/refs.bib`, `paper/figures/*.pdf`) is ready to compile with `pdflatex`/`bibtex` or upload directly to Overleaf or arXiv.
