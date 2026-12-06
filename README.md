# Multimodal Sentiment Detection of Code-Mixed Daraz Product Reviews

Official implementation of **"Optimizing ResNet-18 and DeiT-Tiny with Hyperparameter Tuning and Data Augmentation in a Hybrid RoBERTa Multimodal Model for Sentiment Detection of Code-Mixed Daraz Product Reviews"**.

**IS794 – Deep Learning | Group 05 | Information Systems, Universitas Multimedia Nusantara (UMN)**

---

## 📋 Overview

Customer reviews on Daraz (one of the largest e-commerce platforms in Bangladesh) often combine a short text with a buyer photo. Classifying the sentiment of such reviews is hard because the texts are **code-mixed** (Bangla script, English, and Banglish, i.e. Bangla written in Latin letters) and the labels are **heavily imbalanced** (87.8% Positive, 8.4% Negative, 3.8% Neutral).

This project builds a **hybrid multimodal model** in which **RoBERTa** reads the review text (translated into English) and **ResNet-18** or **DeiT-Tiny** reads the review photo. The two branches are fused by a learned gate to classify each review as **Negative, Neutral, or Positive**.

**Research questions**

| RQ | Question |
|----|----------|
| RQ1 | Do Optuna tuning and data augmentation improve ResNet-18 and DeiT-Tiny, both as image-only classifiers and inside the hybrid model? |
| RQ2 | Does the photo improve sentiment detection compared with text alone? |
| RQ3 | How reliable is the model in terms of overfitting, calibration, and robustness to degraded inputs? |

**Main dataset:** BanglishRev (Hugging Face), retrieved through the Hugging Face API.
**Methodology:** CRISP-DM, implemented in a single Kaggle notebook (T4 GPU, seed 42).
**Best model:** Hybrid RoBERTa + DeiT-Tiny tuned with Optuna → **Macro-F1 64.4%**, **Accuracy 87.7%**.

### Key Features

- **Multimodal gated fusion**: text and image features are projected into a shared 256-d space and combined with a learned gate, so the model learns how much to trust each modality.
- **Auxiliary loss and modality dropout**: two auxiliary heads keep both branches informative, and the photo or text is randomly dropped during training so the model still works for reviews **without a photo**.
- **Code-mixed text pipeline**: language detection, Banglish → Bangla transliteration (mBART-50), then Bangla → English translation (NLLB-200).
- **Controlled tuning experiment**: three scenarios per image encoder (E1 default, E2 Optuna, E3 Optuna + augmentation), evaluated both image-only and inside the hybrid model.
- **Leakage-free evaluation**: stratified **group** k-fold split by product, so no product appears in more than one subset.
- **Reliability tools**: bootstrap confidence intervals, McNemar's test, temperature scaling + isotonic calibration, robustness tests, and Grad-CAM.
- **Deployment**: Gradio web application on Hugging Face (with or without photo input).

---

## 🎯 Key Contributions

- **Product-grouped multimodal benchmark** of code-mixed Daraz reviews (8,871 photo-text pairs from 643 products) with review-level photo matching, verified by file name, CLIP similarity, and manual inspection.
- **Controlled comparison** of default, tuned, and augmented ResNet-18 / DeiT-Tiny against tuned classical and neural baselines, with bootstrap confidence intervals.
- **Ablation of the photo**: removing or shuffling photos at test time changes macro-F1 by less than 1 pp, showing that the gain over text-only RoBERTa (+6.2 pp, or 10.6%) comes mainly from **joint training of the text branch**, not from the photo.
- **Explicit overfitting check in model selection**: runs with a train–validation gap above 15 pp are excluded before choosing the final model.
- **Calibrated model**: Expected Calibration Error reduced from **20.9% to 1.3%**, enabling automatic triage of confident predictions.
- **Public web application** that reproduced the notebook predictions for 50 of 50 checked test reviews.

---

## Project Architecture / Research Workflow

The project follows the six CRISP-DM phases.

```mermaid
flowchart LR
    A[Business<br/>Understanding] --> B[Data<br/>Understanding]
    B --> C[Data<br/>Preparation]
    C --> D[Modeling]
    D --> E[Evaluation]
    E --> F[Deployment]
    E -. iterate .-> D
    E -. iterate .-> C
```

| Phase | Input | Process | Output |
|-------|-------|---------|--------|
| Business Understanding | Daraz review problem | Define 3-class sentiment goal, macro-F1 as main metric | Research questions RQ1–RQ3 |
| Data Understanding | BanglishRev (Hugging Face) | Stream JSON with `ijson`, derive labels from star rating, EDA | 324,408 reviews from 16,305 products |
| Data Preparation | Raw reviews + photos | Cleaning, deduplication, language detection, translation, photo resizing (224×224), grouped split | 8,871 photo-text pairs + text-only pool |
| Modeling | Prepared data | Baselines, RoBERTa, ResNet-18 / DeiT-Tiny, hybrid gated model, Optuna tuning | Trained models (E1, E2, E3) |
| Evaluation | Validation and test sets | Macro-F1, bootstrap CI, McNemar, ablation, calibration, robustness, Grad-CAM, k-fold | Final model selection |
| Deployment | Final model | Gradio app on Hugging Face + static results website | Public application |

### Hybrid Model Architecture

```
Review text ──► Translation to English ──► RoBERTa ──► mean pooling ──► Linear+GELU+LN ──► t ─┐
                                                                                              ├─► gate g ─► h = g·t + (1−g)·i ─► Dropout ─► Linear ─► Negative / Neutral / Positive
Review photo ─► Resize 224×224 ──► ResNet-18 or DeiT-Tiny ─► Linear+GELU+LN ──► i ────────────┘
                                          (aux head on t)   (aux head on i)
```

**Tools and frameworks:** Python, PyTorch, timm, Hugging Face Transformers, scikit-learn, Optuna, Gradio, NLLB-200, mBART-50, CLIP ViT-B/32.

---

## 🚀 Installation

### Requirements

- Python 3.10+
- PyTorch (with CUDA for GPU training)
- NVIDIA GPU (the experiments were run on a Kaggle **T4 GPU**)
- (Optional) A Hugging Face access token (`HF_TOKEN`). It is **not needed to download the dataset**, only to upload the app to Hugging Face Spaces
- About 5 GB of free disk space for the raw data used in the experiment

### Setup

1. Clone the repository:
```bash
git clone https://github.com/mirasophia/is794-daraz-multimodal-sentiment.git
cd is794-daraz-multimodal-sentiment
```

2. Create a conda environment:
```bash
conda create -n daraz-sentiment python=3.10
conda activate daraz-sentiment
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

> **Running on Kaggle (recommended):** upload the notebook, enable a **GPU T4** accelerator and Internet, then (only if you want to deploy to Hugging Face Spaces) add your token under *Add-ons → Secrets* as `HF_TOKEN`. The first cell installs the required packages automatically.

---

## 📊 Dataset Preparation

### BanglishRev

The data are retrieved **directly through the Hugging Face API** (`huggingface_hub.list_repo_files` and `hf_hub_download`), with no manual download. Labels are derived from star ratings.

| Item | Description |
|------|-------------|
| Source | BanglishRev: Bangla-English and code-mixed e-commerce review dataset (Daraz) |
| Link | https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset |
| Full repository | 1 JSON file (2.05 GB) + 109 ZIP archives of photos (51.8 GB) |
| Used in this project | JSON file + first 3 photo archives (about 1.5 GB) |
| Languages | Bangla script, English, Banglish (often mixed in one sentence) |
| Photo file name | `review-PID-a-b.jpg` (PID = product id, a = review position, b = photo position) |
| Label mapping | Rating 1–2 → Negative, 3 → Neutral, 4–5 → Positive |

**Extraction statistics**

| Stage | Count |
|-------|-------|
| Products read from JSON | 127,848 |
| Reviews with text | 324,408 (from 16,305 products) |
| Reviews with their own photo | 15,166 |
| After cleaning (text pool) | 199,715 reviews |
| Final multimodal pairs (after removing 159 duplicate photos) | **8,871 pairs from 643 products** |

**Product-grouped split of the multimodal dataset**

| Subset | Negative | Neutral | Positive | Total | Products |
|--------|----------|---------|----------|-------|----------|
| Train | 605 | 211 | 4,846 | 5,662 | 409 |
| Validation | 145 | 46 | 1,228 | 1,419 | 103 |
| Test | 182 | 67 | 1,541 | 1,790 | 131 |
| **Total** | 932 | 324 | 7,615 | 8,871 | 643 |

A separate text-only pool (13,697 train / 3,959 test reviews, with no shared product) is used for the text baselines and for fine-tuning RoBERTa.

### Data structure

The notebook exports two tables (`dataset_clean_text.csv` and `dataset_multimodal_final.csv`). Main columns:

| Column | Description |
|--------|-------------|
| `product_id`, `review_idx` | Product identifier and review position (also used to match the photo) |
| `review_text` | Original review text |
| `review_text_en` | Review translated into English |
| `review_text_clean` | Lower-cased text without symbols (for TF-IDF and BiLSTM) |
| `translation_source` | How the text was translated (none, NLLB-200, or transliteration + NLLB-200) |
| `language` | Detected language: English, Bangla, Banglish, or Mixed |
| `rating`, `label`, `sentiment` | Star rating and the derived class (Negative / Neutral / Positive) |
| `root_category` | Product category |
| `image_path` / `image_file` | Matched review photo (multimodal table only) |
| `subset` | train / validation / test (multimodal table only) |

### Download

The notebook downloads the dataset automatically through the Hugging Face API:

**Dataset:** [BanglishRev on Hugging Face](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset)

Once the notebook has run, the data are organized as follows:

```
is794-daraz-multimodal-sentiment/
├── data/                     # Text-formatted dataset files (*.txt)
│   └── *.txt
└── (downloaded at runtime)
    ├── reviews v1.json       # Product metadata + reviews (streamed with ijson)
    └── photo archives (.zip) # First 3 archives, photos named review-PID-a-b.jpg
```

---

## 🏋️ Training

All training is done inside `notebooks/IS794_C_Group05_FinalProject.ipynb`. Run the cells from top to bottom (on Kaggle: **Save & Run All**).

**Training setup**

| Setting | Value |
|---------|-------|
| Hardware | Kaggle T4 GPU |
| Random seed | 42 |
| Optimizer | AdamW, linear warm-up, gradient clipping at 1.0 |
| Loss | Class-weighted cross-entropy, label smoothing 0.05 |
| Max epochs / early stopping | 5 epochs, patience 2 (on validation macro-F1) |
| Batch size | 16 (mixed precision) |
| RoBERTa max length | 96 tokens |
| Text encoder | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Image encoders | ResNet-18 (512-d), DeiT-Tiny (192-d), ImageNet pretrained |
| Fusion dimension | 256 |

**Optuna budget (TPE sampler, maximizing validation macro-F1)**

| Model | Trials |
|-------|--------|
| Image encoders and hybrid model | 10 trials × 2 epochs |
| RoBERTa fine-tuning | 4 trials |
| BiLSTM | 6 trials |
| Simple CNN | 5 trials |

**Experiment scenarios per image encoder**

| Scenario | Description |
|----------|-------------|
| E1 | Default settings |
| E2 | Best hyperparameters found by Optuna |
| E3 | E2 + image augmentation (random resized crop 0.8–1.0, horizontal flip, rotation ≤ 10°, color jitter 0.2) |

**Hyperparameter search space of the hybrid model**

| Hyperparameter | Range | E1 default |
|----------------|-------|------------|
| Text learning rate | 1e-5 to 5e-5 (log) | 2.0e-5 |
| Image learning rate | 1e-5 to 3e-4 (log) | 1.0e-4 |
| Fusion learning rate | 3e-4 to 3e-3 (log) | 1.0e-3 |
| Weight decay | 1e-4 to 5e-2 (log) | 0.01 |
| Image fine-tuning mode | head, last, full | full |
| Modality dropout | 0.0 to 0.5 | 0.20 |
| Auxiliary weight λ | 0.0 to 0.5 | 0.30 |

**Best hyperparameters found by Optuna**

| Hyperparameter | ResNet-18 | DeiT-Tiny |
|----------------|-----------|-----------|
| Image-only: learning rate | 2.11e-4 | 1.10e-5 |
| Image-only: weight decay | 1.8e-5 | 7.6e-3 |
| Image-only: fine-tuning mode | last | head |
| Hybrid: text learning rate | 3.13e-5 | 1.83e-5 |
| Hybrid: image learning rate | 1.07e-5 | 2.54e-4 |
| Hybrid: fusion learning rate | 2.80e-3 | 1.62e-3 |
| Hybrid: weight decay | 0.0176 | 0.0041 |
| Hybrid: fine-tuning mode | head | head |
| Hybrid: modality dropout | 0.15 | 0.43 |
| Hybrid: auxiliary weight λ | 0.26 | 0.30 |

The final model uses the **Hybrid DeiT-Tiny (E2)** column.

**Model selection rule (fixed before testing):** only E2 and E3 runs are candidates; a run whose train macro-F1 is more than 15 pp above its validation macro-F1 is excluded; the remaining run with the highest validation macro-F1 is selected.

> **Quick test:** in the configuration cell, set `FAST_MODE = True` to run a much smaller version (fewer products, epochs, Optuna trials, folds, and seeds) just to check that the pipeline works. The reported results use `FAST_MODE = False`.

**Run the notebook locally**
```bash
jupyter notebook notebooks/IS794_C_Group05_FinalProject.ipynb
```

> The notebook also writes `mm_model.py` (model architecture) and `app.py` (Gradio application) when it runs.

**Run the web application locally** (after the notebook has generated the files):
```bash
python app.py
```

---

## 📊 Results

### Test performance (1,790 reviews, product-grouped split)

| Model | Accuracy (%) | Macro-F1 (%) | 95% CI (%) |
|-------|--------------|--------------|------------|
| Majority (always Positive) | 86.1 | 30.8 | 30.5–31.1 |
| Text: Linear SVM (TF-IDF) | 86.6 | 56.5 | 52.7–60.3 |
| Text: BiLSTM | 78.7 | 50.9 | 48.1–53.8 |
| Text: RoBERTa | 77.8 | 58.2 | 55.6–61.1 |
| Image only: ResNet-18 (best) | 82.0 | 35.6 | 33.7–37.4 |
| Image only: DeiT-Tiny (default) | 71.5 | 35.4 | 33.0–37.8 |
| TF-IDF + CNN (SVM) | 83.7 | 53.5 | 50.3–56.8 |
| Hybrid RoBERTa + ResNet-18 (E1) | 85.5 | 62.6 | 59.5–65.9 |
| **Hybrid RoBERTa + DeiT-Tiny (E2, final)** | **87.7** | **64.4** | **61.2–67.9** |

The final model reaches a **macro AUC of 89.9%**, with per-class F1 of 68.3% (Negative), 30.8% (Neutral), and 94.2% (Positive).

### Answers to the research questions

**RQ1: Effect of tuning and augmentation.** No scenario improved significantly over its default run. For the image-only DeiT-Tiny, tuning even lowered macro-F1 by 4.6 pp. Inside the hybrid model, differences ranged from −2.2 to +1.7 pp and were not significant. The main value of tuning was to reveal and avoid overfitting.

**RQ2: Contribution of the photo.** The hybrid model is significantly better than RoBERTa (+6.2 pp, 95% CI 3.0–10.0), but removing the photo lowers macro-F1 by only 0.8 pp (to 63.6%) and shuffling photos gives 64.7%. The gain comes mainly from joint training of the text branch. The gate assigns on average 66.9% of the fused vector to the text and 33.1% to the photo.

**RQ3: Reliability.**

| Aspect | Result |
|--------|--------|
| Overfitting | Train 71.4% / Val 62.1% / Test 64.4% (gap 9.3 pp, slight) |
| Calibration (ECE) | 20.9% → 11.5% (temperature scaling) → **1.3%** (+ isotonic regression) |
| Photo degradation | Blur, darkening, noise, JPEG compression lower macro-F1 by at most 1.8 pp |
| Text perturbation | Typos −1.4 pp, no emoji −0.7 pp, upper-case −2.7 pp |
| Grouped 5-fold CV | 60.7% mean macro-F1 (std 1.7 pp) |
| 3 seeds | 62.4% mean macro-F1 (std 1.6 pp) |
| Automatic triage | With a calibrated-confidence threshold of 90.7%, 87.2% of test reviews are decided automatically with macro-F1 66.4% |

### Per-language performance (final model, macro-F1)

| English | Bangla | Banglish | Mixed |
|---------|--------|----------|-------|
| 66.9% | 59.6% | 65.5% | 68.6% |

### Deployment

- **Live application:** https://maathew7-sentimen-ulasan-daraz.hf.space
- **Results website (73 result cards):** https://huggingface.co/spaces/maathew7/hasil-sentimen-ulasan-daraz
- The application translates a review in any language, predicts sentiment with or without a photo, and shows class probabilities, calibrated confidence, the text/photo share of the gate, influential words, and a Grad-CAM map.
- It reproduced the notebook predictions for **50 of 50** test reviews with a mean latency of 17 ms per review.

### Limitations

- Optuna used only 10 trials × 2 epochs, and final training ran for at most 5 epochs (limited by one Kaggle session).
- Only 3 of the 109 photo archives were used, and most photos show the product rather than a defect.
- The validation and test sets contain only 46 and 67 Neutral reviews, so Neutral recall is unstable.
- Labels are derived from star ratings, which do not always match the text.
- Banglish translation sometimes changes the meaning, and the cased RoBERTa model is sensitive to upper-case text.

---

## 🏗️ Project Structure

```
is794-daraz-multimodal-sentiment/
├── data/
│   └── *.txt                                # Text-formatted dataset files
├── notebooks/
│   └── IS794_C_Group05_FinalProject.ipynb   # Complete CRISP-DM Kaggle experiment notebook
├── .gitignore                               # Git ignore rules
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation
```

The notebook covers every CRISP-DM step in order: Problem Definition → Preparation → Data Acquisition → EDA (before cleaning) → Preprocessing → EDA (after cleaning) → Data Splitting → Baseline → Text Model (RoBERTa) → Image-Only Models (ResNet-18 and DeiT-Tiny) → Multimodal Model → Evaluation → Final Results → Deployment → Conclusion.

---

## 🙏 Acknowledgments

- **Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN)**
- Department of Information Systems, Faculty of Engineering and Informatics, Universitas Multimedia Nusantara
- BanglishRev authors, for providing the dataset
- Pretrained models: RoBERTa (TimeLMs / CardiffNLP), ResNet-18, DeiT-Tiny, NLLB-200, mBART-50, and CLIP ViT-B/32

---

## 📧 Contact

For questions or issues, please:
- Open an issue on [GitHub](https://github.com/mirasophia/is794-daraz-multimodal-sentiment/issues)
- Contact: matthew7@student.umn.ac.id
