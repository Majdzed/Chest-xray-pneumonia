# Chest X-Ray Pneumonia Detection (ResNet-18)

Binary classification of pediatric chest X-ray images (**NORMAL** vs. **PNEUMONIA**) using PyTorch transfer learning with a pretrained **ResNet-18** backbone, class-weighted cross-entropy loss, two-phase fine-tuning, error analysis, and **Grad-CAM** interpretability.

## Project Overview

This repository contains [chest_xray_pneumonia_resnet.ipynb](chest_xray_pneumonia_resnet.ipynb), an end-to-end deep learning workflow developed for GPU execution (tested on an NVIDIA Tesla T4 in Google Colab/Kaggle) using the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset.

### Key Highlights
- **Stratified Validation Split Fix:** The original dataset ships with only 16 images in `val` (8 `NORMAL`, 8 `PNEUMONIA`). The notebook merges `train` and `val` and creates an 85/15 stratified split (`random_state=42`) using subtypes extracted from filenames (`normal`, `bacteria`, `virus`) while keeping the 624-image `test` split untouched.
- **Class Imbalance Handling:** Applies inverse-frequency class weights (`NORMAL`: `1.94`, `PNEUMONIA`: `0.67`) to `nn.CrossEntropyLoss`.
- **Two-Phase Training:**
  1. **Feature Extraction (5 epochs):** Trains only the replaced 2-class linear head (`model.fc`) with the ResNet-18 backbone frozen.
  2. **Full Fine-Tuning (5 epochs):** Unfreezes all layers and fine-tunes end-to-end with a lower learning rate and `ReduceLROnPlateau`.
- **Validation Threshold Sweep & Error Analysis:** Searches probability thresholds on the validation set to maximize F1 while enforcing Pneumonia Recall >= 0.95, then inspects False Negatives and False Positives.
- **Grad-CAM Visualization:** Hooks into `model.layer4[-1]` to highlight spatial regions driving pneumonia predictions.

---

## Dataset Summary

Downloaded via `kagglehub` (`paultimothymooney/chest-xray-pneumonia`), totaling **5,856** `.jpeg` images:

| Split (Re-split) | Images | Notes |
| --- | ---: | --- |
| **Train** | 4,447 | 85% of merged original `train` + `val`, stratified by `sub_type` |
| **Validation** | 785 | 15% of merged original `train` + `val`, stratified by `sub_type` |
| **Test** | 624 | Original `test` set (234 `NORMAL`, 390 `PNEUMONIA`) |
| **Total** | **5,856** | 1,583 `NORMAL` / 4,273 `PNEUMONIA` overall |

### Preprocessing & Augmentations
All images are converted to 3-channel `RGB` (handling mixed grayscale `L` and `RGB` files) and normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`):
- **Train:** `Resize((224, 224))`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(10)`, `ToTensor()`, `Normalize`
- **Val / Test:** `Resize((224, 224))`, `ToTensor()`, `Normalize`

---

## Training Pipeline

| Phase | Trainable Layers | Optimizer & LR | Scheduler | Epochs | Checkpoint | Best Val Metrics |
| --- | --- | --- | --- | :---: | --- | --- |
| **1. Head Training** | `model.fc` only | `AdamW(lr=1e-3, weight_decay=1e-4)` | None | 5 | `best_resnet18.pth` | Loss: `0.1603`, Acc: `0.9389`, Recall: `0.9468` (Epoch 5) |
| **2. Fine-Tuning** | All layers | `AdamW(lr=1e-4, weight_decay=1e-4)` | `ReduceLROnPlateau(factor=0.5, patience=1)` | 5 | `best_resnet18_finetuned.pth` | Loss: `0.0520`, Acc: `0.9885`, Recall: `0.9931` (Epoch 4) |

---

## Test Set Results (`best_resnet18_finetuned.pth`)

Evaluated on the held-out 624-image test set (validation-tuned threshold: `0.50`, Val F1: `0.9923`):

- **Overall Accuracy:** `0.85` (85%)
- **ROC-AUC:** `0.9599`

| Class | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | ---: |
| **NORMAL (0)** | 0.98 | 0.60 | 0.75 | 234 |
| **PNEUMONIA (1)** | 0.81 | 0.99 | 0.89 | 390 |
| **Macro Avg** | 0.89 | 0.80 | 0.82 | 624 |
| **Weighted Avg** | 0.87 | 0.85 | 0.84 | 624 |

### Confusion Matrix
```text
                 Predicted
              NORMAL  PNEUMONIA
Actual NORMAL   141       93
    PNEUMONIA     3      387
```
- **False Negatives:** 3 missed pneumonia cases
- **False Positives:** 93 normal cases flagged as pneumonia (reflecting high sensitivity / recall priority for screening)

---

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch with CUDA support recommended (CPU fallback is supported)
- A Kaggle account / credentials configured if running `kagglehub` outside Kaggle/Colab environments

### Installation
Install the required Python packages:
```bash
pip install torch torchvision torchinfo kagglehub pandas numpy scikit-learn matplotlib pillow tqdm
```

### Running the Notebook
1. Clone the repository:
   ```bash
   git clone https://github.com/Majdzed/Chest-xray-pneumonia.git
   cd Chest-xray-pneumonia
   ```
2. Open [chest_xray_pneumonia_resnet.ipynb](chest_xray_pneumonia_resnet.ipynb) in Jupyter, VS Code, or Google Colab.
3. Run the cells sequentially to download the dataset, train both phases, evaluate on the test set, inspect misclassifications, and generate Grad-CAM overlays.

> **Note on DataLoader workers on Windows:** The notebook configures `num_workers=2` and `persistent_workers=True`. If running locally on Windows and encountering multiprocessing issues, set `num_workers=0` and `persistent_workers=False`.

---

## Repository Structure

```text
.
├── chest_xray_pneumonia_resnet.ipynb   # Full training, evaluation, error analysis, and Grad-CAM notebook
└── README.md                           # Project documentation
```
