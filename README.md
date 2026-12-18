
# Indic Manuscript Restoration

### Deep Learning-Based Restoration and Text Extraction from Tamil Palm-Leaf Manuscripts Using R2R and HINT

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-blue.svg)](https://colab.research.google.com/)

**[Access Full Project Resources: Code, Dataset, Artifacts & Model Checkpoints](https://drive.google.com/drive/folders/1mXPTaPb9JVW6Kotenq2UHx5YihzEhAJ1)**

A comparative study of modern deep learning-based image restoration architectures for enhancing degraded Tamil palm-leaf manuscripts and extracting historical text.

This project investigates two recent image restoration networks:

- **Retrieve-to-Restore (R2R)** — CVPR 2026
- **Hierarchical multI-head atteNtion driven Transformer (HINT)** — ICCV 2025

The work covers benchmark reproduction using publicly released pretrained weights, fine-tuning on Tamil palm-leaf manuscript images, and quantitative evaluation against traditional image thresholding techniques.

---

## Table of Contents

- [Overview](#overview)
- [Models Investigated](#models-investigated)
- [Experimental Workflow](#experimental-workflow)
- [Results](#results)
- [Visual Comparisons](#visual-comparisons)
- [Repository Structure](#repository-structure)
- [Notebooks](#notebooks)
- [Dataset](#dataset)
- [Experimental Environment](#experimental-environment)
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Full Code, Artifacts and Model Checkpoints](#full-code-artifacts-and-model-checkpoints)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)
- [Author](#author)
- [License](#license)

---

## Overview

Palm-leaf manuscripts are an important source of historical and literary knowledge. However, ageing, faded ink, discoloration, uneven illumination, cracks, and physical deterioration make their digitization and interpretation challenging.

Traditional thresholding techniques often struggle with these degradations, while generative restoration methods may introduce details that were not present in the original manuscript.

This project explores regression-based image restoration models to improve text extraction while retaining the structural characteristics of the original manuscripts.

### Research Objectives

- Reproduce the published results of R2R and HINT using their released pretrained weights.
- Evaluate both architectures on standard image restoration benchmarks.
- Fine-tune the networks using paired Tamil palm-leaf manuscript images.
- Compare deep learning-based restoration against classical thresholding techniques.
- Evaluate manuscript text extraction using F-measure and PSNR.
- Study the limitations of pretrained restoration models when transferred to historical document imagery.

---

## Models Investigated

### 1. Retrieve-to-Restore (R2R)

**Paper:** Retrieve-to-Restore: Efficient All-in-One Image Restoration with a Retrieval-Based Degradation Bank.

**Conference:** CVPR 2026

R2R uses a NAFNet-based restoration backbone with a retrieval-based degradation bank. It retrieves task-specific priors to handle different image degradation types within a unified restoration framework.

In this project, the released model was evaluated on image deraining and dehazing benchmarks before being fine-tuned for Tamil manuscript text extraction.

**Original implementation:** https://github.com/cscxwang/R2R

### 2. HINT

**Paper:** Devil is in the Uniformity: Exploring Diverse Learners within Transformer for Image Restoration.

**Conference:** ICCV 2025

HINT introduces a hierarchical multi-head attention mechanism designed to reduce redundant feature learning in Transformer-based restoration networks.

The model uses channel rearrangement, unequal attention heads, and shared query-key caching to improve feature representation.

In this project, separate pretrained HINT checkpoints were evaluated for image deraining, dehazing, and snow-related restoration before conducting manuscript fine-tuning.

**Original implementation:** https://github.com/joshyZhou/HINT

---

## Experimental Workflow

The experiments are organized into two stages.

### Stage 1: Benchmark Reproduction

Both models were evaluated using their publicly released pretrained checkpoints.

| Dataset | Task | Images |
|---|---|---:|
| Rain100L | Image Deraining | 100 |
| SOTS Outdoor | Image Dehazing | 500 |

**Evaluation metrics:**
- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index Measure (SSIM)

The reproduced results were compared against the corresponding research publications.

### Stage 2: Tamil Manuscript Fine-Tuning

Both architectures were adapted to the **Tamil Palm Leaf Manuscript Dataset (THPLMD)**.

The manuscript experiments used:

- 158 paired training samples.
- 41 held-out test samples.
- 256 × 256 training crops.
- L1 reconstruction loss.
- Fine-tuning from released pretrained weights.

The restoration pipeline converts degraded palm-leaf manuscript images into enhanced representations, followed by Otsu thresholding to obtain binary text images.

**Evaluation metrics:**
- F-measure
- PSNR

---

## Results

### 1. Benchmark Reproduction

The following table summarizes the reproduced benchmark results.

| Model | Dataset | PSNR (dB) | SSIM |
|---|---|---:|---:|
| R2R | Rain100L | 37.45 | 0.980 |
| R2R | SOTS Outdoor | 31.43 | 0.978 |
| HINT | Rain100L | 40.06 | 0.986 |
| HINT | SOTS Outdoor | Not reproduced | Not reproduced |

The reproduced R2R and HINT Rain100L results closely match the corresponding reported paper results.

**Evaluation note:** RGB and Y-channel evaluation protocols differ between the original implementations. The HINT Rain100L result above uses Y-channel evaluation, following the HINT evaluation protocol.

The released HINT SOTS checkpoint produced NaN outputs during testing. The cause could not be established.

The HINT Snow100K checkpoint was subjected to a smoke test rather than a complete benchmark reproduction.

### 2. Tamil Manuscript Text Extraction

The following results were obtained on the 41 held-out manuscript test samples.

| Method | F-measure | PSNR (dB) |
|---|---:|---:|
| Otsu Thresholding | 27.76 | 3.83 |
| Sauvola Thresholding | 41.24 | 8.49 |
| R2R Released + Otsu | 27.76 | 3.83 |
| R2R Fine-tuned + Otsu | 84.16 | 16.27 |
| HINT Fine-tuned | **85.71** | **16.74** |

Both fine-tuned models substantially outperform the classical thresholding baselines.

HINT achieved an F-measure of 85.71, while fine-tuned R2R achieved 84.16.

The difference is 1.55 F-measure points. However, the models used different training schedules and were evaluated on a single held-out split, so this result does not establish that HINT is inherently superior to R2R.

---

## Visual Comparisons

The project includes qualitative comparisons illustrating:

- Rain100L benchmark restoration.
- R2R manuscript restoration.
- HINT manuscript restoration.
- Input manuscript images versus ground-truth binary text.
- Classical thresholding versus fine-tuned deep learning models.

The comparison visualizations are available in the `results/` directory.

---

## Repository Structure

```text
IndicManuscriptRestoration/
│
├── notebooks/
│   ├── HINT.ipynb
│   ├── R2R_REP_G.ipynb
│   └── exp_tamil.ipynb
│
├── results/
│   ├── benchmark/
│   │   ├── hint_comparison.png
│   │   ├── hint_rain100l_examples.png
│   │   ├── hint_results.txt
│   │   ├── r2r_results.txt
│   │   └── hint_smoke_test.csv
│   │
│   ├── manuscript/
│   │   ├── manuscript_comparison.png
│   │   └── manuscript_results.txt
│   │
│   └── experiment_summary_HINT.txt
│
├── .gitignore
├── LICENSE
└── README.md
```

---

## Notebooks

The implementation and experiments are documented in the following Jupyter notebooks.

| Notebook | Description |
|---|---|
| `R2R_REP_G.ipynb` | R2R benchmark preparation, inference, and evaluation |
| `HINT.ipynb` | HINT benchmark reproduction, checkpoint evaluation, and smoke testing |
| `exp_tamil.ipynb` | Tamil palm-leaf manuscript fine-tuning, restoration, and evaluation |

The notebooks are designed for Google Colab and use the original model implementations.

---

## Dataset

### Tamil Palm Leaf Manuscript Dataset (THPLMD)

The manuscript experiments use the **Tamil Palm Leaf Manuscript Dataset (THPLMD)**.

| Detail | Information |
|---|---|
| Dataset Name | Tamil Palm Leaf Manuscript Dataset |
| Abbreviation | THPLMD |
| Source | Mendeley Data |
| DOI | [10.17632/xz9rx5wfc5.1](https://doi.org/10.17632/xz9rx5wfc5.1) |
| Training Samples | 158 paired samples |
| Testing Samples | 41 held-out samples |

The dataset provides manuscript imagery and corresponding text annotations used for model fine-tuning and evaluation.

The dataset is not redistributed in this GitHub repository. Users should obtain it from the original source and follow its applicable usage terms.

---

## Experimental Environment

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Framework | PyTorch |
| Image Processing | OpenCV, PIL |
| Numerical Computing | NumPy |
| Evaluation | PSNR, SSIM, F-measure |
| Experiment Interface | Jupyter Notebook |

The original R2R and HINT repositories are used as the underlying model implementations.

For reproducibility, the experiments used the following upstream revisions:

- R2R: `bf387d5`
- HINT: `acb5417`

---

## Reproducing the Experiments

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/IndicManuscriptRestoration.git

cd IndicManuscriptRestoration
```

### 2. Open the notebooks

Upload the notebooks to Google Colab or open them in a compatible Jupyter environment.

### 3. Obtain the datasets

Download the required benchmark datasets and the Tamil Palm Leaf Manuscript Dataset (THPLMD) from their original sources.

Configure the dataset paths in the notebooks.

### 4. Obtain pretrained checkpoints

Download the official R2R and HINT checkpoints from their respective upstream repositories.

The manuscript fine-tuned checkpoints are not included in this GitHub repository.

### 5. Execute the experiments

Run the notebooks in the following sequence:

1. `R2R_REP_G.ipynb` — R2R benchmark reproduction.
2. `HINT.ipynb` — HINT benchmark reproduction.
3. `exp_tamil.ipynb` — Tamil manuscript fine-tuning and evaluation.

GPU acceleration is recommended for model inference and fine-tuning.

**Note:** Exact execution may require adapting dependency versions and dataset directory structures to the upstream implementations.

---

## Full Code, Artifacts and Model Checkpoints

The complete research resources are available on Google Drive, including:

- Full experimental source code.
- Tamil Palm Leaf Manuscript Dataset (THPLMD).
- Pretrained R2R and HINT checkpoints.
- Fine-tuned Tamil manuscript model weights.
- Experimental outputs and visual comparisons.
- Additional evaluation results, logs, and supplementary artifacts.

### [Access Complete Project Resources on Google Drive](https://drive.google.com/drive/folders/1mXPTaPb9JVW6Kotenq2UHx5YihzEhAJ1)

This GitHub repository contains the documented research notebooks, selected experimental results, visualizations, and research documentation. Large datasets, model checkpoints, and supplementary artifacts are hosted separately on Google Drive.

---

## Limitations

The current experiments have several limitations:

- The manuscript evaluation uses a single train-test split.
- The R2R and HINT models use different fine-tuning schedules.
- The available ground truth is binary text rather than restored colour manuscript imagery.
- Fine-tuning was performed for a limited number of iterations.
- The contribution of pretrained weights has not been compared against training from scratch.
- Classical Otsu and Sauvola baselines were not extensively tuned.
- OCR character error rate has not yet been evaluated.

The experiments therefore demonstrate improvements in manuscript text extraction, rather than establishing a complete solution for colour manuscript restoration.

---

## Future Work

Potential extensions include:

- Equal-budget experiments across multiple random seeds.
- Training and evaluation from scratch.
- Incorporating GAN-based restoration methods such as Pix2Pix.
- Exploring Vision Transformers and diffusion-based approaches.
- Synthetic degradation generation for colour manuscript restoration.
- Evaluating downstream OCR accuracy using character error rate.
- Extending experiments to other Indic manuscript collections.

---

## References

1. Wang et al., "Retrieve-to-Restore: Efficient All-in-One Image Restoration with a Retrieval-Based Degradation Bank," CVPR 2026.

2. Zhou et al., "Devil is in the Uniformity: Exploring Diverse Learners within Transformer for Image Restoration," ICCV 2025. [arXiv:2503.20174](https://arxiv.org/abs/2503.20174).

3. Isola et al., "Image-to-Image Translation with Conditional Adversarial Networks," CVPR 2017.

### Original Implementations

- [R2R](https://github.com/cscxwang/R2R)
- [HINT](https://github.com/joshyZhou/HINT)

### Dataset

- [Tamil Palm Leaf Manuscript Dataset (THPLMD)](https://doi.org/10.17632/xz9rx5wfc5.1)

---

## Author

**Sarvagya Dwivedi**

B.Tech Computer Science and Engineering  
Birla Institute of Technology, Mesra

- GitHub: [sdShaggy](https://github.com/sdShaggy)
- LinkedIn: [Sarvagya Dwivedi](https://www.linkedin.com/in/sarvagya-dwivedi-4b193429/)

---

## License

This repository is licensed under the MIT License.

See [LICENSE](LICENSE) for details.

