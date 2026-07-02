# 🚀 YOLO-NAS Custom Training

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![SuperGradients](https://img.shields.io/badge/SuperGradients-3.x-orange)
![CUDA](https://img.shields.io/badge/CUDA-11.x%2B-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A practical guide for training **YOLO-NAS** on custom datasets using **SuperGradients**.

This repository contains a Jupyter Notebook demonstrating the complete workflow — from dataset preparation to model training, inference, and real-time camera detection. It is intended as an educational example and complements the official documentation.

---

## 📂 Repository Structure

```text
YOLO-NAS-Custom-Training/
│
├── README.md
└── yolonas_training.ipynb
```

---

## ✨ What You'll Learn

The notebook covers:

* Installing and setting up SuperGradients
* Preparing a custom dataset in YOLO format
* Configuring dataset parameters and class names
* Creating train/val data loaders
* Loading YOLO-NAS models (S / M / L variants)
* Transfer learning with COCO pretrained weights
* Training on a custom dataset with cosine LR scheduling and EMA
* Saving and loading checkpoints
* Resuming interrupted training
* Running inference on images
* Real-time object detection with a webcam

---

## 🚀 Getting Started

### 1. Clone the SuperGradients repository

```bash
git clone https://github.com/Deci-AI/super-gradients.git
```

### 2. Install dependencies

```bash
pip install super-gradients
```

> **Note:** Requires Python 3.8+, PyTorch, and CUDA 11.x+ for GPU training. CPU training is supported but significantly slower.

### 3. Prepare your dataset

Organize your dataset in the following structure:

```text
dataset/
├── images/
│   └── train/        ← training images
├── train/
│   └── labels/       ← training labels
├── val/
│   ├── images/       ← validation images
│   └── labels/       ← validation labels
└── test/
    ├── images/       ← test images
    └── labels/       ← test labels
```

Labels must follow **YOLO format** — one `.txt` file per image, each line:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values are normalized to `[0, 1]`.

### 4. Update the notebook

Open `yolonas_training.ipynb` and update:
- `ROOT_DIR` — path to your dataset root
- `classes` — list of your class names

### 5. Run the notebook step by step

---

## ⚠️ Common Issue: Checkpoint Loading Error

While training YOLO-NAS, if you interrupt training and want to resume from a saved checkpoint, **do not load both `pretrained_weights` and `checkpoint_path` at the same time.** This causes a class count mismatch error because the model tries to initialize from two different weight sources simultaneously.

**❌ Incorrect — causes errors**

```python
model = models.get(
    "yolo_nas_s",
    num_classes=14,
    pretrained_weights="coco",       # ← remove this when loading a checkpoint
    checkpoint_path="checkpoints/ckpt_best.pth"
)
```

**✅ Correct — load checkpoint only**

```python
model = models.get(
    "yolo_nas_s",
    num_classes=14,
    checkpoint_path="checkpoints/ckpt_best.pth"
)
```

> Use `pretrained_weights="coco"` **only** when starting a brand new training session.  
> When resuming or running inference, use `checkpoint_path` only.

---

## 📚 References

* [Official YOLO-NAS Documentation](https://docs.ultralytics.com/models/yolo-nas/)
* [LearnOpenCV — YOLO-NAS Overview](https://learnopencv.com/yolo-nas/)
* [LearnOpenCV — Train YOLO-NAS on Custom Dataset](https://learnopencv.com/train-yolo-nas-on-custom-dataset/)
* [LearnOpenCV GitHub Example](https://github.com/spmallick/learnopencv/tree/master/Train-YOLO-NAS-on-Custom-Dataset)
* [SuperGradients GitHub Repository](https://github.com/Deci-AI/super-gradients)

---

## 📄 Disclaimer

This repository is an educational example built on top of the official **YOLO-NAS** and **SuperGradients** projects. All credit for the model architecture and training framework belongs to their respective authors.

---

## ⭐ If this repository helped you, consider giving it a star!