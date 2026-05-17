# 🫁 Pneumonia Detection from Chest X-Rays

Deep learning pipeline for pneumonia detection using EfficientNet-B0 fine-tuned on 5,800 chest X-rays.

## Results
| Metric | Score |
|--------|-------|
| Test Accuracy | 91% |
| AUC-ROC | 97.42% |
| Pneumonia Recall | 97% |

## Visualizations
### Grad-CAM Explainability
![Grad-CAM](outputs/gradcam.png)

### ROC Curve
![ROC](outputs/roc_curve.png)

### Confusion Matrix
![CM](outputs/confusion_matrix.png)

## Architecture
- **Model**: EfficientNet-B0 (pretrained on ImageNet, fine-tuned)
- **Custom classifier head**: Dropout → Linear(1280, 256) → ReLU → Linear(256, 2)
- **Class imbalance**: WeightedRandomSampler + weighted CrossEntropyLoss
- **Optimizer**: AdamW with CosineAnnealingLR scheduler
- **Early stopping**: patience=5
- **Experiment tracking**: Weights & Biases

## Tech Stack
PyTorch · EfficientNet · HuggingFace · Optuna · Grad-CAM · W&B · scikit-learn

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) — 5,216 train / 16 val / 624 test images

## Setup
```bash
pip install torch torchvision matplotlib scikit-learn optuna wandb opencv-python tqdm Pillow seaborn
python main.py
```