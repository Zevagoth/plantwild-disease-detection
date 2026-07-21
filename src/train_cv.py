"""Train ConvNeXt-Base on PlantWild with Stratified 5-fold Cross-Validation."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ConvNeXt_Base_Weights
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import (PlantWildDataset, collect_manifest,
                     filter_small_classes, make_label_encoding)

# ---------- config ----------
SEED = 42
N_FOLDS = 5
TEST_SIZE = 0.15
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 4
EPOCHS_HEAD = 4
EPOCHS_FINE = 12
LR_HEAD = 1e-3
LR_FINE = 3e-5
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
EARLY_STOP_PATIENCE = 4
GRAD_ACCUM_STEPS = 2   # effective batch = 32

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "plantwild"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def build_model(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """ConvNeXt-Base with a custom classifier head."""
    weights = ConvNeXt_Base_Weights.IMAGENET1K_V1
    model = models.convnext_base(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    in_features = model.classifier[2].in_features  # 1024
    model.classifier[2] = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, num_classes),
    )
    return model


def unfreeze_last_stage(model: nn.Module) -> None:
    """Unfreeze ConvNeXt stage 4 (features.7) + classifier."""
    for name, p in model.named_parameters():
        p.requires_grad = (
            name.startswith("features.7") or name.startswith("classifier")
        )


def run_epoch(model, loader, criterion, optimizer, device, train: bool, scaler=None):
    model.train(train)
    total_loss, total_correct, total = 0.0, 0, 0
    accum_count = 0
    if train and optimizer is not None:
        optimizer.zero_grad()
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(imgs)
                if train:
                    loss = criterion(logits, labels) / GRAD_ACCUM_STEPS
                else:
                    loss = criterion(logits, labels)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                accum_count += 1
                if accum_count >= GRAD_ACCUM_STEPS:
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad()
                    accum_count = 0
        if train:
            effective_loss = loss.item() * GRAD_ACCUM_STEPS
        else:
            effective_loss = loss.item()
        total_loss += effective_loss * imgs.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    if train and accum_count > 0 and optimizer is not None:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()
    return total_loss / total, total_correct / total


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_one_fold(fold_idx: int, train_df, val_df, classes, train_tf, eval_tf, device):
    print(f"\n==================== Fold {fold_idx}/{N_FOLDS} ====================")
    train_ds = PlantWildDataset(train_df, transform=train_tf)
    val_ds = PlantWildDataset(val_df, transform=eval_tf)

    cls_w = compute_class_weights(train_df["label"].values, len(classes)).to(device)
    print(f"  train size: {len(train_ds)}, val size: {len(val_ds)}")
    print(f"  class-weight range: [{cls_w.min().item():.3f}, {cls_w.max().item():.3f}]")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=NUM_WORKERS > 0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True,
                            persistent_workers=NUM_WORKERS > 0)

    model = build_model(len(classes), freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda")

    history = {"train_loss": [], "val_loss": [], "train_acc": [],
               "val_acc": [], "phase": []}
    best_val_acc = 0.0
    best_path = MODELS_DIR / f"fold_{fold_idx}.pth"

    print("  -- Phase 1: head only --")
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    for epoch in range(1, EPOCHS_HEAD + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True, scaler)
        vl_loss, vl_acc = run_epoch(model, val_loader, criterion, None, device, False, None)
        history["train_loss"].append(tr_loss); history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc); history["val_acc"].append(vl_acc)
        history["phase"].append("head")
        print(f"  [head {epoch}/{EPOCHS_HEAD}] tr_acc={tr_acc:.4f} val_acc={vl_acc:.4f} "
              f"({time.time()-t0:.1f}s)")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save({"model_state": model.state_dict(),
                        "classes": classes,
                        "num_classes": len(classes),
                        "fold": fold_idx,
                        "best_val_acc": best_val_acc,
                        "best_epoch": epoch,
                        "best_phase": "head"}, best_path)

    print("  -- Phase 2: fine-tune stage 4 + classifier --")
    unfreeze_last_stage(model)
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR_FINE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_FINE)
    patience_counter = 0
    for epoch in range(1, EPOCHS_FINE + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True, scaler)
        vl_loss, vl_acc = run_epoch(model, val_loader, criterion, None, device, False, None)
        scheduler.step()
        history["train_loss"].append(tr_loss); history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc); history["val_acc"].append(vl_acc)
        history["phase"].append("fine")
        improved = vl_acc > best_val_acc
        marker = "*" if improved else " "
        print(f"  [fine {epoch:2d}/{EPOCHS_FINE}] tr_acc={tr_acc:.4f} val_acc={vl_acc:.4f}{marker} "
              f"lr={scheduler.get_last_lr()[0]:.2e} ({time.time()-t0:.1f}s)")
        if improved:
            best_val_acc = vl_acc
            torch.save({"model_state": model.state_dict(),
                        "classes": classes,
                        "num_classes": len(classes),
                        "fold": fold_idx,
                        "best_val_acc": best_val_acc,
                        "best_epoch": epoch,
                        "best_phase": "fine"}, best_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  early stopping at epoch {epoch} (no improvement for "
                      f"{EARLY_STOP_PATIENCE} epochs)")
                break

    return {"history": history, "best_val_acc": best_val_acc}


def main() -> int:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"Dataset root: {DATA_ROOT}")
    df = collect_manifest(DATA_ROOT)
    print(f"Raw manifest: {len(df)} images, {df['class_name'].nunique()} classes")
    df = filter_small_classes(df)
    df, classes = make_label_encoding(df)
    print(f"After filtering classes with <5 samples: {len(df)} images, {len(classes)} classes")

    train_tf, eval_tf = get_transforms()

    cv_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED
    )
    cv_df = cv_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"\nCV pool: {len(cv_df)}, held-out test: {len(test_df)}")

    test_class_counts = Counter(test_df["label"].tolist())
    full_class_counts = Counter(df["label"].tolist())
    ratios = [test_class_counts[c] / full_class_counts[c] for c in range(len(classes))]
    print(f"Per-class test ratio: mean={np.mean(ratios):.3f}, "
          f"min={min(ratios):.3f}, max={max(ratios):.3f}")

    (MODELS_DIR / "test_indices.json").write_text(json.dumps({
        "test_paths": test_df["path"].tolist(),
        "test_labels": test_df["label"].tolist(),
        "classes": classes,
        "seed": SEED,
        "dataset_root": str(DATA_ROOT),
    }))
    test_df.to_csv(MODELS_DIR / "test_split.csv", index=False)
    cv_df.to_csv(MODELS_DIR / "cv_split.csv", index=False)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []
    fold_histories = []
    overall_t0 = time.time()
    for fold_idx, (tr_local, vl_local) in enumerate(skf.split(cv_df, cv_df["label"]), 1):
        train_df = cv_df.iloc[tr_local].reset_index(drop=True)
        val_df = cv_df.iloc[vl_local].reset_index(drop=True)
        result = train_one_fold(fold_idx, train_df, val_df, classes,
                                train_tf, eval_tf, device)
        fold_results.append({
            "fold": fold_idx,
            "best_val_acc": result["best_val_acc"],
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
        })
        fold_histories.append({"fold": fold_idx, "history": result["history"]})
        elapsed = time.time() - overall_t0
        print(f"  Fold {fold_idx} done. best_val_acc={result['best_val_acc']:.4f}. "
              f"Elapsed total: {elapsed/60:.1f} min")
        torch.cuda.empty_cache()

    accs = np.array([r["best_val_acc"] for r in fold_results])
    summary = {
        "fold_results": fold_results,
        "mean_val_acc": float(accs.mean()),
        "std_val_acc": float(accs.std()),
        "min_val_acc": float(accs.min()),
        "max_val_acc": float(accs.max()),
        "n_folds": N_FOLDS,
        "n_test_holdout": int(len(test_df)),
        "n_classes": len(classes),
        "n_total": int(len(df)),
        "backbone": "convnext_base",
        "config": {
            "img_size": IMG_SIZE, "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
            "epochs_head": EPOCHS_HEAD, "epochs_fine_max": EPOCHS_FINE,
            "lr_head": LR_HEAD, "lr_fine": LR_FINE,
            "weight_decay": WEIGHT_DECAY, "test_size": TEST_SIZE,
            "label_smoothing": LABEL_SMOOTHING,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "class_weighted_loss": True,
            "mixed_precision": "fp16",
            "seed": SEED,
        },
    }
    (OUTPUTS_DIR / "cv_results.json").write_text(json.dumps(summary, indent=2))
    (OUTPUTS_DIR / "cv_history.json").write_text(json.dumps(fold_histories, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for fh in fold_histories:
        h = fh["history"]
        eps = list(range(1, len(h["train_acc"]) + 1))
        axes[0].plot(eps, h["val_loss"], label=f"fold {fh['fold']}", alpha=0.8)
        axes[1].plot(eps, h["val_acc"], label=f"fold {fh['fold']}", alpha=0.8)
    axes[0].set_title("Validation loss across folds (ConvNeXt-Base)")
    axes[0].set_xlabel("epoch"); axes[0].grid(True, alpha=0.3); axes[0].legend()
    axes[1].set_title("Validation accuracy across folds (ConvNeXt-Base)")
    axes[1].set_xlabel("epoch"); axes[1].grid(True, alpha=0.3); axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "cv_curves.png", dpi=150)
    plt.close()

    print(f"\n5-fold CV complete (ConvNeXt-Base on PlantWild).")
    print(f"  val_acc: mean={accs.mean()*100:.2f}% +/- std={accs.std()*100:.2f}%")
    print(f"  range: [{accs.min()*100:.2f}%, {accs.max()*100:.2f}%]")
    print(f"  Total time: {(time.time()-overall_t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
