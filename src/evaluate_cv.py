"""Evaluate the 5-fold ConvNeXt-Base ensemble on the held-out PlantWild test set."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support, accuracy_score,
                             cohen_kappa_score, matthews_corrcoef, log_loss)
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from train_cv import (IMG_SIZE, BATCH_SIZE, NUM_WORKERS, build_model)
from dataset import PlantWildDataset

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def short(name: str) -> str:
    return name.strip()


def get_eval_tf():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_tta_tfs():
    base = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    norm = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
    return [
        transforms.Compose(base + norm),
        transforms.Compose(base + [transforms.RandomHorizontalFlip(p=1.0)] + norm),
        transforms.Compose(base + [transforms.RandomRotation((10, 10))] + norm),
        transforms.Compose(base + [transforms.RandomRotation((-10, -10))] + norm),
    ]


def predict_softmax(model, loader, device) -> np.ndarray:
    model.eval()
    all_probs = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(imgs)
            probs = torch.softmax(logits.float(), dim=1)
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def bootstrap_ci(metric_fn, y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    test_info = json.loads((MODELS_DIR / "test_indices.json").read_text())
    classes = test_info["classes"]
    n_classes = len(classes)

    test_df = pd.read_csv(MODELS_DIR / "test_split.csv")
    print(f"Held-out test size: {len(test_df)}, classes: {n_classes}")

    fold_paths = sorted(MODELS_DIR.glob("fold_*.pth"))
    print(f"Found {len(fold_paths)} fold checkpoints")

    tta_tfs = get_tta_tfs()
    print(f"Using TTA with {len(tta_tfs)} views x {len(fold_paths)} folds = "
          f"{len(tta_tfs) * len(fold_paths)} forward passes")

    sum_probs = None
    y_true = test_df["label"].values
    for tta_idx, tf in enumerate(tta_tfs):
        ds = PlantWildDataset(test_df, transform=tf)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
        for fold_path in fold_paths:
            ckpt = torch.load(fold_path, map_location=device, weights_only=False)
            model = build_model(num_classes=n_classes, freeze_backbone=False).to(device)
            model.load_state_dict(ckpt["model_state"])
            probs = predict_softmax(model, loader, device)
            sum_probs = probs if sum_probs is None else sum_probs + probs
            print(f"  TTA {tta_idx+1}/{len(tta_tfs)} fold {ckpt['fold']} -> shape={probs.shape}")
            del model
            torch.cuda.empty_cache()

    avg_probs = sum_probs / (len(tta_tfs) * len(fold_paths))
    y_pred = avg_probs.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    nll = log_loss(y_true, avg_probs, labels=list(range(n_classes)))

    top3 = (np.argsort(-avg_probs, axis=1)[:, :3] == y_true[:, None]).any(axis=1).mean()
    top5 = (np.argsort(-avg_probs, axis=1)[:, :5] == y_true[:, None]).any(axis=1).mean()
    top10 = (np.argsort(-avg_probs, axis=1)[:, :10] == y_true[:, None]).any(axis=1).mean()

    print("Computing 95% bootstrap CIs...")
    acc_lo, acc_hi = bootstrap_ci(accuracy_score, y_true, y_pred)
    f_macro_lo, f_macro_hi = bootstrap_ci(
        lambda a, b: precision_recall_fscore_support(a, b, average="macro", zero_division=0)[2],
        y_true, y_pred)
    f_weighted_lo, f_weighted_hi = bootstrap_ci(
        lambda a, b: precision_recall_fscore_support(a, b, average="weighted", zero_division=0)[2],
        y_true, y_pred)

    metrics = {
        "ensemble_test_accuracy": float(acc),
        "ensemble_acc_95ci": [acc_lo, acc_hi],
        "top3_accuracy": float(top3),
        "top5_accuracy": float(top5),
        "top10_accuracy": float(top10),
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f_macro),
        "macro_f1_95ci": [f_macro_lo, f_macro_hi],
        "weighted_precision": float(p_w),
        "weighted_recall": float(r_w),
        "weighted_f1": float(f_w),
        "weighted_f1_95ci": [f_weighted_lo, f_weighted_hi],
        "cohen_kappa": float(kappa),
        "matthews_corrcoef": float(mcc),
        "log_loss": float(nll),
        "num_test_samples": int(len(y_true)),
        "num_classes": n_classes,
        "n_folds": len(fold_paths),
        "tta_views": len(tta_tfs),
        "backbone": "convnext_base",
    }
    (OUTPUTS_DIR / "test_metrics_cv.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    report = classification_report(y_true, y_pred, target_names=classes,
                                   digits=4, zero_division=0)
    (OUTPUTS_DIR / "classification_report_cv.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(cm_norm, annot=False, cmap="Blues", ax=ax, cbar=True,
                xticklabels=False, yticklabels=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (normalized) - "
                 f"5-fold CV ensemble + TTA on PlantWild ({n_classes} classes) - "
                 f"accuracy={acc:.4f}")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix_cv.png", dpi=150)
    plt.close()

    p_c, r_c, f_c, sup_c = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0,
        labels=list(range(n_classes)))
    order = np.argsort(f_c)
    show_idx = list(order[:25]) + list(order[-25:])
    fig, ax = plt.subplots(figsize=(10, 14))
    ax.barh([short(classes[i]) for i in show_idx], f_c[show_idx], color="#3a7bd5")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("F1-score")
    ax.set_title(f"Per-class F1 (worst 25 + best 25 of {n_classes} PlantWild classes)")
    for i, idx in enumerate(show_idx):
        ax.text(f_c[idx] + 0.005, i, f"{f_c[idx]:.2f} (n={int(sup_c[idx])})",
                va="center", fontsize=7)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "per_class_f1_cv.png", dpi=150)
    plt.close()

    eval_tf = get_eval_tf()
    full_eval = PlantWildDataset(test_df, transform=eval_tf)
    correct_idx = np.where(y_pred == y_true)[0]
    wrong_idx = np.where(y_pred != y_true)[0]
    rng = np.random.default_rng(0)
    pick_correct = rng.choice(correct_idx, size=min(8, len(correct_idx)), replace=False) \
        if len(correct_idx) > 0 else np.array([], dtype=int)
    pick_wrong = rng.choice(wrong_idx, size=min(4, len(wrong_idx)), replace=False) \
        if len(wrong_idx) > 0 else np.array([], dtype=int)
    picks = list(pick_correct) + list(pick_wrong)

    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ax_, pos in zip(axes.flatten(), picks):
        img, _ = full_eval[int(pos)]
        arr = img.numpy() * std + mean
        arr = np.clip(arr.transpose(1, 2, 0), 0, 1)
        ax_.imshow(arr); ax_.axis("off")
        p, l = int(y_pred[pos]), int(y_true[pos])
        conf = float(avg_probs[pos, p])
        color = "green" if p == l else "red"
        ax_.set_title(f"true: {short(classes[l])[:25]}\npred: {short(classes[p])[:25]} "
                      f"({conf:.2f})", color=color, fontsize=8)
    for ax_ in axes.flatten()[len(picks):]:
        ax_.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "sample_predictions_cv.png", dpi=150)
    plt.close()

    confidences = avg_probs.max(axis=1)
    correct_mask = (y_pred == y_true).astype(int)
    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(confidences, bins) - 1
    bin_ids = np.clip(bin_ids, 0, 9)
    bin_acc, bin_conf, bin_count = [], [], []
    for b in range(10):
        mask = bin_ids == b
        if mask.sum() > 0:
            bin_acc.append(correct_mask[mask].mean())
            bin_conf.append(confidences[mask].mean())
            bin_count.append(int(mask.sum()))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.plot(bin_conf, bin_acc, "o-", color="#1f5c3a", label="model")
    for c, a, n in zip(bin_conf, bin_acc, bin_count):
        ax.annotate(f"n={n}", (c, a), textcoords="offset points",
                    xytext=(5, -10), fontsize=8)
    ax.set_xlabel("predicted confidence"); ax.set_ylabel("observed accuracy")
    ax.set_title("Reliability diagram (calibration)")
    ax.grid(True, alpha=0.3); ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "calibration_curve.png", dpi=150)
    plt.close()

    print(f"\nAll outputs saved under {OUTPUTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
