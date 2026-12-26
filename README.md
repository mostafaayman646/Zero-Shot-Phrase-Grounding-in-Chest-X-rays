<div align="center">

# Zero-Shot Phrase Grounding in Chest X-rays

**Give it a chest X-ray and the name of a finding, and it draws a box around where that finding appears.**

![Python](https://img.shields.io/badge/Language-Python-2374C6?style=for-the-badge&labelColor=263238&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-2374C6?style=for-the-badge&labelColor=263238&logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Run_on-Kaggle-2374C6?style=for-the-badge&labelColor=263238&logo=kaggle&logoColor=white)
![Dataset](https://img.shields.io/badge/Data-NIH_ChestX--ray14-2374C6?style=for-the-badge&labelColor=263238)
![Use](https://img.shields.io/badge/Use-Research_only-A8560F?style=for-the-badge&labelColor=263238)

Systems and Biomedical Engineering · Cairo University · Fall 2026

[Highlights](#highlights) · [Pipeline](#pipeline) · [Results](#results) · [Run it](#getting-started) · [Reports](#reports) · [Team](#team)

</div>

---

## Highlights

| **0.414** | **0.299** | **8** |
|:---:|:---:|:---:|
| Best mean IoU<br><sub>RadZero + small head, 146 test pairs</sub> | Zero-shot mean IoU<br><sub>Frozen RadZero, 696 test pairs</sub> | Thoracic findings<br><sub>with expert bounding boxes</sub> |

The best model is trained on expert boxes, so it is **not** zero-shot. Frozen RadZero uses boxes only to tune its settings.

<p align="center">
  <img src="Notebooks/RadZero_experiments/radzero_localization_results/demo_examples.png" width="100%" alt="RadZero heatmaps with predicted and expert boxes on three chest X-rays">
  <br><sub>Frozen RadZero. Red: predicted box. Green dashed: expert box.</sub>
</p>

## Pipeline

```mermaid
flowchart LR
    A[Chest X-ray] --> C[Vision-language model]
    B[Finding name] --> C
    C --> D[Similarity heatmap]
    D -.->|optional| E[Small trained head]
    D --> F[Threshold and largest region]
    E --> F
    F --> G[Bounding box]

    classDef io fill:#DCEEE9,stroke:#263238,color:#263238
    classDef core fill:#2374C6,stroke:#185388,color:#FFFFFF
    classDef head fill:#A8560F,stroke:#773D0B,color:#FFFFFF
    class A,B,G io
    class C,D,F core
    class E head
```

**Findings:** Atelectasis · Cardiomegaly · Effusion · Infiltration · Mass · Nodule · Pneumonia · Pneumothorax

## Methods

| Method | Idea | Expert boxes used for |
|---|---|---|
| BioViL | Patch-text cosine similarity (15×15 map) | Tuning |
| RadZero | Similarity-based cross-attention (37×37 map) | Tuning |
| Grad-CAM | Heatmap from an image-label classifier | Thresholds |
| B0 / B1 | Mask head / box head on BioViL features | Training |
| Fine-tuned BioViL | Last encoder stages unfrozen | Training |
| RadZero v3 | Location prior, map ensemble, box rescaling | Tuning |
| RadZero + head | Three dilated convolutions on RadZero maps, 5 seeds | Training |

## Results

### Small test split (146 pairs, 109 patients)

| Method | Mean IoU |
|---|:---:|
| **RadZero + head** † | **0.414** |
| RadZero v3 † | 0.376 |
| B0 † | 0.366 |
| Supervised head | 0.350 |
| RadZero, re-tuned † | 0.332 |
| Fine-tuned BioViL † | 0.318 |
| BioViL, zero-shot | 0.239 |
| Grad-CAM † | 0.230 |
| B1 † | 0.211 |

### Large test split (696 pairs, 509 patients)

| Method | Mean IoU |
|---|:---:|
| RadZero v3 † | 0.355 |
| **RadZero, frozen** | **0.299** |
| BioViL v2 † | 0.204 |
| Grad-CAM | 0.188 |
| BioViL v1 | 0.175 |

<sub>† Post-hoc: the test split had already been opened. Scores from the two splits are not comparable.</sub>

<p align="center">
  <img src="Notebooks/RadZero_experiments/common_split_results/per_finding.png" width="100%" alt="Mean IoU by finding for RadZero, RadZero v3 and RadZero with head">
</p>

Cardiomegaly gains the most from the trained head (0.50 → 0.79). Nodule and Atelectasis remain hard.

## Repository structure

```text
.
├── Notebooks/
│   ├── BioViL experiments/     # Data cleaning, BioViL, Grad-CAM, supervised heads, fine-tuning
│   └── RadZero_experiments/    # Zero-shot RadZero, v3 variants, final head, saved results
├── Phase_I.pdf
├── Phase_II.pdf
├── Phase_III.pdf               # Final report
└── README.md
```

## Getting started

The notebooks are written for **Kaggle** with a GPU.

1. Attach the [NIH ChestX-ray14 dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data).
2. Run the notebooks below. Attach earlier outputs as inputs where a later notebook needs them.

| Step | Notebook | Purpose |
|:---:|---|---|
| 1 | [`phase-i-vi`](Notebooks/BioViL%20experiments/nih-chest-x-rays-phase-i-vi.ipynb) | Data preparation, BioViL and supervised heads |
| 2 | [`phase-vi-vii`](Notebooks/BioViL%20experiments/nih-chest-x-rays-phase-vi-vii.ipynb) | Calibration, augmentation, per-finding results |
| 3 | [`biovil_vs_gradcam`](Notebooks/BioViL%20experiments/nih_chest_xray_localization_biovil_vs_gradcam.ipynb) | Large-split comparison and cached maps |
| 4 | [`partial-fine-tuning`](Notebooks/BioViL%20experiments/partial-fine-tuning-of-biovil-s-v2.ipynb) | Last-stage fine-tuning experiment |
| 5 | [`radzero-localization`](Notebooks/RadZero_experiments/radzero-localization.ipynb) | Frozen zero-shot RadZero |
| 6 | [`radzero-improve`](Notebooks/RadZero_experiments/radzero-improve.ipynb) | Variants A to F, including v3 |
| 7 | [`radzero-comparison`](Notebooks/RadZero_experiments/radzero-comparison.ipynb) | Common-split comparison and final head |

The trained head is saved as [`radzero_head.pt`](Notebooks/RadZero_experiments/common_split_results/radzero_head.pt).

## Limitations

- Test sets were reused in later experiments, so the ranking needs a fresh test set.
- Few expert boxes make the confidence intervals wide.
- NIH image-level labels were mined from reports and contain errors.
- **Not clinically validated. Do not use for diagnosis.**

## Reports

[Phase I](Phase_I.pdf) · [Phase II](Phase_II.pdf) · [Phase III](Phase_III.pdf)

## References

1. Wang et al., *ChestX-ray8*, CVPR 2017.
2. Boecking et al., *Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing*, ECCV 2022.
3. Park et al., *RadZero*, arXiv:2504.07416, 2025.
4. Selvaraju et al., *Grad-CAM*, ICCV 2017.

## Team

<div align="center">

**Mostafa Ayman** · **Samar Hatem** · **Mariam Sherif** · **Rahma Fathy**

</div>
