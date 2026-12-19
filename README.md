# ProDiag

Label-free failure detection in medical Vision-Language Models (`BiomedCLIP`, `PubMedCLIP`, `PLIP`, `OpenAI CLIP`) under cross-hospital and cross-device domain shifts using single-pass Prompt Disagreement and label-free Class-Conditioned Prompt Disagreement (CC-PD).

**Project Page & Interactive Demo:** https://kasra-borjloo.github.io/ProDiag/  
**Paper (PDF):** https://kasra-borjloo.github.io/ProDiag/ProDiag_paper.pdf  
**Preprint DOI (Zenodo v2):** https://doi.org/10.5281/zenodo.25411973

## Overview

Instead of running $K$ augmented copies of a medical image through the vision encoder (Image-TTA), we pre-compute and cache text embeddings for a curated set of semantically equivalent clinical prompts once prior to deployment, then measure cross-prompt disagreement (probability variance, Jensen-Shannon divergence, and label flip rate) from a single vision-encoder forward pass.

We evaluate across two clinical imaging modalities and four public datasets:
- **Chest X-Ray (Tuberculosis):** Montgomery County CXR (USA, $N=138$) and Shenzhen Hospital CXR (China, $N=662$)
- **Dermatology (Skin Lesions):** HAM10000 dermoscopy ($N=7{,}818$ binary; $N=1{,}253$ 5-class) and PAD-UFES-20 smartphone photos ($N=2{,}298$ binary; $N=2{,}106$ 5-class; $N=1{,}297$ patient-deduplicated)

## Key Results (BiomedCLIP, Fixed Canonical Classifier, RTX 4070 Ti)

- **Inference Latency (batch=1):** Prompt Disagreement runs in **9.17 ms/image** (759.7 MB peak VRAM) vs. **44.21 ms/image** (870.4 MB) for 16x Image-TTA (**4.82x speedup**). Online causal rolling-buffer CC-PD (`W=64`) adds **0.066 ms/image**.
- **PAD-UFES-20 5-Class ($N=2{,}106$ images / $1{,}297$ unique patients):** Single-pass Prompt Disagreement (Var: **0.683**, E-AURC **0.194**; JSD: **0.677**, patient-clustered 95% CI `[0.653, 0.702]`) outperforms Standard 16x TTA (0.573; cluster-bootstrap $p = 2.5 \times 10^{-11}$), Safe 16x TTA (0.599; $p = 1.1 \times 10^{-7}$), canonical MSP (0.638; $p = 2.0 \times 10^{-3}$), and ZPE-weighted PID (0.632). One-image-per-patient DeLong ($N=1{,}297$) confirms $p = 4.5 \times 10^{-6}$ vs. Safe TTA and $p = 0.023$ vs. MSP. On HAM10000 5-class ($N=1{,}253$), Prompt JSD (0.660) and PID (0.664) also outperform canonical MSP (0.572).
- **Shenzhen CXR ($N=662$):** Label-free **Class-Conditioned Prompt Disagreement (CC-PD)** lifts raw Prompt JSD from 0.619 to **0.730 AUROC** (0.134 E-AURC) on the fixed canonical classifier—surpassing Standard TTA (0.655) and Safe TTA (0.697, $p=0.060$) while matching canonical MSP (0.741, $p=0.258$)—and reaches **0.740 AUROC** on own prompt-ensemble predictions (vs. ensemble MSP 0.689). CC-PD converges by batch size $B=64$ (`0.717 ± 0.004`) and lifts causal streaming (`W=64`) to `0.677 ± 0.008`.
- **Prompt Taxonomy & PID:** Mixing negation prompts with syntactic/synonym prompts degrades failure-detection AUROC by 0.06–0.23 across all four evaluated VLMs; unsupervised ZPE weighting (PID) rescues mixed pools (`0.545 -> 0.676` on Montgomery, $p=2.2\times 10^{-5}$; `0.553 -> 0.610` on Shenzhen, $p=2.5\times 10^{-9}$) and composes orthogonally with CC-PD (`0.737` / `0.688`).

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
│   ├── eval_ccpd_stress.py   # Batch-size, causal streaming, prevalence-skew, E2E latency
│   ├── eval_pid_baseline.py  # ZPE-weighted PID baseline vs uniform PD & CC-PD
│   ├── compute_stats.py      # Fixed-classifier DeLong + patient-clustered bootstrap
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

# CC-PD stress tests, PID baseline, statistical tests, and figures
python scripts/eval_ccpd.py
python scripts/eval_ccpd_stress.py
python scripts/eval_pid_baseline.py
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
