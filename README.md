# PlantWild Plant Disease Detection

A Computer Vision & Deep Learning project for classifying plant diseases in natural ("in-the-wild") field conditions using state-of-the-art Convolutional Neural Networks (**ConvNeXt-Base**).

---

## 📌 Project Overview

Traditional plant disease classification models often struggle on real-world field imagery due to complex backgrounds, lighting variations, and occlusion. This project fine-tunes **ConvNeXt-Base** on the **PlantWild** dataset using advanced regularization and transfer learning techniques to ensure robust real-world generalization.

---

## 🛠️ Key Technical Features

- **Model Architecture**: Pre-trained ConvNeXt-Base fine-tuned using a two-phase training strategy:
  1. *Phase 1*: Frozen backbone, training head only.
  2. *Phase 2*: Full network fine-tuning with differential learning rates.
- **Validation**: Stratified 5-Fold Cross-Validation for reliable performance estimation.
- **Regularization & Training Enhancements**:
  - Label Smoothing
  - Early Stopping
  - Cosine Annealing Learning Rate Scheduler
  - Data Augmentations (Color Jitter, Random Flip/Rotation, Normalization)
- **Frameworks & Libraries**: PyTorch, torchvision, HuggingFace Transformers, OpenCV, scikit-learn.

---

## 📁 Repository Structure

```
.
├── src/               # Python source code for data loading, model architecture, & training
├── docs/              # Project reports and presentations (.pdf / .docx / .pptx)
├── pyproject.toml     # Environment and dependency specification
├── uv.lock            # Lockfile for reproducible builds
└── README.md          # Project documentation
```

---

## 🚀 Quick Start

### Installation

```bash
git clone git@github.com:Zevagoth/plantwild-disease-detection.git
cd plantwild-disease-detection

# Install dependencies using uv or pip
uv sync  # or: pip install torch torchvision transformers scikit-learn opencv-python
```

---

## 👤 Author

**Hisham Jawarneh**  
- Bachelor of Science in Data Science & Artificial Intelligence, Hashemite University  
- GitHub: [@Zevagoth](https://github.com/Zevagoth)  
- LinkedIn: [Hisham Jawarneh](https://www.linkedin.com/in/hisham-jawarneh-983670364/)
