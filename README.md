# ProDiag

Label-free failure detection in medical Vision-Language Models (`BiomedCLIP`, `PubMedCLIP`, `PLIP`, `OpenAI CLIP`) under cross-hospital and cross-device domain shifts using single-pass Prompt Disagreement and label-free Class-Conditioned Prompt Disagreement (CC-PD).

**Project Page & Interactive Demo:** https://kasra-borjloo.github.io/ProDiag/  
**Paper (PDF):** https://kasra-borjloo.github.io/ProDiag/ProDiag_paper.pdf  
**Preprint DOI (Zenodo):** https://doi.org/10.5281/zenodo.25305294

## Overview

Instead of running $K$ augmented copies of a medical image through the vision encoder (Image-TTA), we pre-compute and cache text embeddings for a curated set of semantically equivalent clinical prompts once prior to deployment, then measure cross-prompt disagreement (probability variance, Jensen-Shannon divergence, and label flip rate) from a single vision-encoder forward pass.

We evaluate across two clinical imaging modalities and four public datasets:
- **Chest X-Ray (Tuberculosis):** Montgomery County CXR (USA, $N=138$) and Shenzhen Hospital CXR (China, $N=662$)
- **Dermatology (Skin Lesions):** HAM10000 dermoscopy ($N=7{,}818$ binary; $N=1{,}253$ 5-class) and PAD-UFES-20 smartphone photos ($N=2{,}298$ binary; $N=2{,}106$ 5-class; $N=1{,}297$ patient-deduplicated)

## Key Results (BiomedCLIP, RTX 4070 Ti)

- **Inference Latency (batch=1):** Prompt Disagreement runs in **9.17 ms/image** (759.7 MB peak VRAM) vs. **44.21 ms/image** (870.4 MB) for 16x Image-TTA (**4.82x speedup**).
- **PAD-UFES-20 (5-Class, $N=2{,}106$):** Prompt Disagreement (JSD) reaches **0.670 AUROC** [0.647, 0.691], **0.332 AURC**, and **0.199 E-AURC**, significantly outperforming both Standard 16x Image-TTA (0.616 AUROC, DeLong $p = 4.1 \times 10^{-12}$) and Clinically-Safe 16x Image-TTA (0.635 AUROC, DeLong $p = 3.7 \times 10^{-8}$; 0.234 E-AURC). Gains hold identically on patient-level deduplicated evaluation ($N=1{,}297$: 0.661 vs. 0.624).
- **Shenzhen CXR ($N=662$):** Label-free **Class-Conditioned Prompt Disagreement (CC-PD)** achieves **0.740 AUROC** (Pct-Var), **0.209 AURC**, **0.134 E-AURC**, and **0.778 FPR@95%TPR**, outperforming MSP (0.689), 3-seed Standard 16x TTA (0.651 ± 0.012), and 3-seed Safe 16x TTA (0.706 ± 0.012) at 4.82x lower latency.
- **Prompt Taxonomy:** Mixing negation prompts with syntactic/synonym prompts degrades failure-detection AUROC by 0.06–0.23 across all four VLMs due to negation collapse in CLIP text encoders.

## Repository Structure

```text
ProDiag/
├── configs/                  # Clinical prompt ensembles and label mappings
│   ├── prompts_tb.yaml
│   ├── prompts_derm.yaml
│   └── derm_mapping.yaml
├── scripts/                  # Reproducible data, evaluation, stats, and figure scripts
│   ├── download_cxr.py
│   ├── download_derm.py
│   ├── eval_cxr.py
│   ├── eval_cxr_tta.py
│   ├── eval_derm.py
│   ├── eval_derm_tta.py
│   ├── eval_ccpd.py
│   ├── compute_stats.py
│   └── make_figures.py
├── figures/                  # Generated plots (.png and .pdf)
├── paper/                    # Standalone LaTeX manuscript (main.tex, refs.bib, figures/)
├── utils.py                  # Shared dataset loaders, metrics, and CC-PD helpers
└── requirements.txt
```

## Reproducing Experiments

```bash
pip install -r requirements.txt

# Download datasets
python scripts/download_cxr.py
python scripts/download_derm.py

# Chest X-Ray & Dermatology benchmarks (4 VLMs + Image-TTA)
python scripts/eval_cxr.py
python scripts/eval_cxr_tta.py
python scripts/eval_derm.py
python scripts/eval_derm_tta.py

# CC-PD analysis, statistical tests (bootstrap CI, DeLong, M-ablation), and figures
python scripts/eval_ccpd.py
python scripts/compute_stats.py
python scripts/make_figures.py
```

## Paper & Interactive Demo

- **Paper:** The standalone LaTeX manuscript in `paper/` (`main.tex`, `refs.bib`, `figures/*.pdf`) compiles directly with `pdflatex`/`bibtex` or Overleaf.
- **Interactive Demo:** A standalone Gradio demo (ready for local launch or HuggingFace Spaces) is provided in `demo/`:
  ```bash
  pip install -r demo/requirements.txt
  python demo/app.py
  ```
