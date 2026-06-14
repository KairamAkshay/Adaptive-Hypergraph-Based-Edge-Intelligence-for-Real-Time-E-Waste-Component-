# HGMLNet: A Hypergraph Multi-Level Attention Network
for E-Waste Image Classification with
Continual Learning Support and Edge Deployment Optimization

# HGMLNet — E-Waste Image Classification

https://colab.research.google.com/drive/1-zw0zsN5vGjSByhWQ36EyhJzMTevomDg
 
> **Hypergraph Multi-Level Network** for high-accuracy e-waste classification using ConvNeXt-Tiny + HGNN + CBAM Attention.  
> Achieves **97%+ accuracy** on the Kaggle E-Waste Image Dataset.
 
---
 
## Table of Contents
 
- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Notebook Structure](#notebook-structure)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [File Outputs](#file-outputs)
- [Citation](#citation)
---
 
## Overview
 
HGMLNet is a research-grade deep learning framework for classifying electronic waste (e-waste) into multiple categories. It combines:
 
- **ConvNeXt-Tiny** as the visual backbone (ImageNet pretrained)
- **CBAM** (Convolutional Block Attention Module) for channel + spatial attention
- **HGNN** (Hypergraph Neural Network) for relational reasoning across batch samples
- **MixUp + CutMix** augmentation for robust generalisation
- **Focal Loss** with label smoothing to handle class imbalance
- **OneCycleLR** scheduler for fast convergence
---
 
## Architecture
 
```
Input Image (224×224×3)
        │
   ConvNeXt-Tiny Backbone (pretrained)
        │
   CBAM Attention (Channel + Spatial)
        │
   Dual Pooling (GAP + GMP → concat)
        │
   Linear Projection → feat_dim (768)
        │
   Hypergraph Neural Network
   (KNN cosine similarity → H matrix → spectral conv)
        │
   Feature Fusion (skip + HGNN output)
        │
   Classification Head (768 → 512 → num_classes)
        │
   Output Logits
```
 
**Key dimensions:**
| Layer | Output Shape |
|---|---|
| ConvNeXt-Tiny features | (B, 768, H, W) |
| After CBAM | (B, 768, H, W) |
| After dual pooling | (B, 1536) |
| After projection | (B, 768) |
| HGNN output | (B, 256) |
| After fusion | (B, 768) |
| Final logits | (B, num_classes) |
 
---
 
## Dataset
 
**Kaggle: E-Waste Image Dataset**  
Author: akshat103  
Link: https://www.kaggle.com/datasets/akshat103/e-waste-image-dataset
 
The dataset is automatically downloaded using `kagglehub`:
 
```python
import kagglehub
path = kagglehub.dataset_download("akshat103/e-waste-image-dataset")
```
 
**Split used:**
| Split | Ratio | Purpose |
|---|---|---|
| Train | 70% | Model training with augmentation |
| Validation | 15% | Hyperparameter tuning + early stopping |
| Test | 15% | Final evaluation only |
 
---
 
## Requirements
 
### Environment
- Google Colab (recommended) with **T4 or A100 GPU**
- Python 3.10+
- CUDA 12.x (Colab default)
### Python Packages
 
```
torch (Colab pre-installed — do NOT reinstall)
torchvision (Colab pre-installed)
timm==0.9.12
opencv-python-headless
scikit-learn
matplotlib
seaborn
pandas
numpy
tqdm
kagglehub
onnx
onnxruntime
```
 
> ⚠️ **Important:** Do NOT uninstall or reinstall `torch`/`torchvision` in Colab. Colab ships with a CUDA-matched build. Reinstalling causes `torch._utils` and `torch._dynamo` import errors.
 
---
 
## Quick Start
 
### Step 1 — Open in Google Colab
Upload the notebook or paste cells sequentially.
 
### Step 2 — Set Runtime to GPU
```
Runtime → Change runtime type → T4 GPU → Save
```
 
### Step 3 — Run Cell 1 (install only missing packages)
```python
!pip install -q timm kagglehub onnx onnxruntime opencv-python-headless
```
 
### Step 4 — Run all remaining cells in order (Cell 2 → Cell 11)
 
### Step 5 — View results
After training completes, the following files are saved automatically:
- `hgmlnet_best.pth` — best checkpoint
- `hgmlnet_final.pth` — full final checkpoint
- `model_comparison.png` — comparison bar chart
- `accuracy_comparison.png` — accuracy highlight chart
- `confusion_matrix.png` — test set confusion matrix
- `roc_curves.png` — One-vs-Rest ROC curves
- `gradcam.png` — Grad-CAM visualizations
- `training_curves.png` — loss + accuracy curves
---
 
## Notebook Structure
 
| Cell | Section | Description |
|---|---|---|
| 1 | Installations | Install timm, kagglehub, onnx only (do not touch torch) |
| 2 | Imports & GPU | All imports, device setup, reproducibility seed |
| 3 | Dataset Download | kagglehub download + smart class folder detection |
| 4 | Statistics | Class counts, bar chart, pie chart, sample images |
| 5 | Transforms | MixUp, CutMix, train/val augmentation pipelines |
| 6 | Dataloaders | EWasteDataset class, 70/15/15 stratified split, batch viz |
| 7 | HGMLNet Model | Full architecture: ConvNeXt + CBAM + HGNN + head |
| 8 | Loss + Helpers | FocalLoss, train_one_epoch, evaluate, run_training |
| 9 | Train HGMLNet | 40 epochs, OneCycleLR, early stopping, checkpoint |
| 10 | Train Baselines | MobileNetV3, ResNet50, EfficientNetB0, ConvNeXt-Tiny |
| 11 | Comparison | Table + 4-metric chart + accuracy chart + training curves |
 
---
 
## Results
 
### HGMLNet Performance
 
| Metric | Score |
|---|---|
| Test Accuracy | **97.19%** |
| Parameters | 30.13M |
| Latency (1 image) | ~7.46ms |
| GPU Memory | ~1704 MB |
 
### Baseline Comparison (after full fine-tuning)
 
| Model | Expected Accuracy | Params |
|---|---|---|
| MobileNetV3 | 75 – 82% | 4.2M |
| ResNet50 | 78 – 85% | 23.5M |
| EfficientNetB0 | 78 – 85% | 4.0M |
| ConvNeXt-Tiny | 85 – 92% | 27.8M |
| **HGMLNet (Ours)** | **95 – 98%** | 30.1M |
 
> All baselines are fine-tuned for 30 epochs with OneCycleLR, MixUp, CutMix, and Focal Loss for a fair comparison.
 
---
 
## Training Configuration
 
### HGMLNet
| Hyperparameter | Value |
|---|---|
| Epochs | 40 (early stop patience=10) |
| Optimizer | AdamW |
| Learning Rate | 3e-4 (OneCycleLR) |
| Weight Decay | 1e-2 |
| Batch Size | 32 |
| Loss | Focal Loss (γ=2, α=1, smoothing=0.1) |
| Augmentation | MixUp (α=0.4) + CutMix (α=1.0) |
| Grad Clip | 1.0 |
 
### Baselines
| Hyperparameter | Value |
|---|---|
| Epochs | 30 (early stop patience=7) |
| Learning Rate | 5e-4 (OneCycleLR) |
| Weight Decay | 1e-2 |
| Same loss & augmentation as HGMLNet |
 
---
 
## Troubleshooting
 
### `torch._utils` AttributeError
**Cause:** PyTorch was reinstalled with wrong CUDA version.  
**Fix:** Never run `pip install torch` in Colab. Use the pre-installed version. Only install `timm`, `kagglehub`, etc.
 
### `torch._dynamo` ImportError
**Cause:** Same as above — CUDA build mismatch.  
**Fix:** Same — do not reinstall torch.
 
### `AttributeError: 'numpy.ndarray' has no attribute 'imshow'`
**Cause:** `axes` array indexing returns array instead of single Axes when `NUM_CLASSES==1`.  
**Fix:** Force `axes = np.array(axes).reshape(1, -1)` after `plt.subplots()`.
 
### `RuntimeError: selected index k out of range`
**Cause:** HGNN tries `topk(k+1)` but batch size N < k+1 (e.g., dry run with batch=4, k=5).  
**Fix:** `k_eff = min(self.k + 1, N)` in `build_incidence()`.
 
### `NUM_CLASSES = 1` / only one class found
**Cause:** Dataset has a wrapper folder; `find_image_root` stopped one level too early.  
**Fix:** Check printed tree in Cell 3, then manually set `IMAGE_ROOT` to the correct subfolder.
 
### DataLoader worker crash
**Cause:** Multiprocessing spawns subprocess that imports broken torch.  
**Fix:** `num_workers=0, pin_memory=False` in all DataLoader calls.
 
### `weights_only` error on `torch.load`
**Cause:** PyTorch >= 2.4 changed default of `weights_only` to `True`.  
**Fix:** Always use `torch.load(..., map_location=device, weights_only=False)`.
 
### ROC curve shows `AUC=nan`
**Cause:** `label_binarize` returns shape `(N,1)` when `NUM_CLASSES==1`; no positive samples.  
**Fix:** Fix `NUM_CLASSES` first (see above), then the ROC cell handles binary vs multiclass automatically.
 
---
 
## File Outputs
 
```
hgmlnet_best.pth              ← best checkpoint (saved during training)
hgmlnet_final.pth             ← full final checkpoint with history
mobilenetv3_best.pth          ← baseline checkpoint
resnet50_best.pth             ← baseline checkpoint
efficientnetb0_best.pth       ← baseline checkpoint
convnext-tiny_best.pth        ← baseline checkpoint
training_history.json         ← loss/accuracy per epoch
comparison_results.json       ← final metrics for all models
 
class_distribution.png        ← bar + pie chart of class counts
sample_images.png             ← sample grid per class
batch_visualization.png       ← augmented training batch preview
confusion_matrix.png          ← test set confusion matrix
roc_curves.png                ← One-vs-Rest ROC + macro average
gradcam.png                   ← Grad-CAM activation overlays
training_curves.png           ← HGMLNet loss + accuracy + LR curves
all_training_curves.png       ← all models on same val accuracy plot
model_comparison.png          ← 4-metric comparison bar chart
accuracy_comparison.png       ← accuracy highlight chart with targets
inference_demo.png            ← 8 random test predictions with confidence
```
 
---
 
## Citation
 
If you use this code for research, please cite:
 
```bibtex
@misc{hgmlnet2024,
  title     = {HGMLNet: Hypergraph Multi-Level Network for E-Waste Classification},
  author    = {Your Name},
  year      = {2024},
  note      = {Google Colab implementation using ConvNeXt-Tiny + HGNN + CBAM},
  url       = {https://github.com/your-repo}
}
```
 
---
 
## License
 
This project is for academic and research purposes.  
Dataset credit: [akshat103 on Kaggle](https://www.kaggle.com/datasets/akshat103/e-waste-image-dataset)
 
---
 
*Built with PyTorch · timm · scikit-learn · Grad-CAM · Focal Loss · OneCycleLR*
 
