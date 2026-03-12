"""
utils/helpers.py
=================
Shared utility functions for the oil-spill YOLOv8 pipeline.

Contents:
  - set_seed()            — reproducible experiments
  - plot_training_curves()— visualise loss / mAP after training
  - plot_confusion_matrix()— pretty confusion matrix from YOLO results
  - export_model()        — export best.pt to ONNX / TFLite / CoreML
  - count_parameters()    — model complexity report
"""

import os
import random
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark     = False
    except ImportError:
        pass
    print(f"[INFO] Random seed set to {seed}")


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(results_csv: str, save_dir: str = "logs") -> None:
    """
    Parse the results.csv produced by Ultralytics and plot loss + mAP curves.

    Args:
        results_csv: Path to results.csv (e.g. 'runs/detect/oil_spill_v1/results.csv')
        save_dir   : Directory where the PNG will be saved (default: logs/)
    """
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        print("[WARN] matplotlib / pandas not installed — skipping plot.")
        return

    csv_path = Path(results_csv)
    if not csv_path.exists():
        print(f"[WARN] results.csv not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()   # Ultralytics adds whitespace

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training Progress — Oil Spill Detection", fontsize=14, fontweight="bold")

    metric_pairs = [
        ("train/box_loss",  "val/box_loss",  "Box Loss"),
        ("train/cls_loss",  "val/cls_loss",  "Class Loss"),
        ("metrics/mAP50",   None,            "mAP @ 0.50"),
        ("metrics/mAP50-95",None,            "mAP @ 0.50:0.95"),
    ]

    for ax, (train_col, val_col, title) in zip(axes.flat, metric_pairs):
        if train_col in df.columns:
            ax.plot(df["epoch"], df[train_col], label="train", linewidth=2)
        if val_col and val_col in df.columns:
            ax.plot(df["epoch"], df[val_col],   label="val",   linewidth=2, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = Path(save_dir) / "training_curves.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Training curves saved to {save_path}")


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    save_path: str = "logs/confusion_matrix.png",
    normalize: bool = True,
) -> None:
    """
    Plot and save a confusion matrix.

    Args:
        matrix      : 2-D numpy array of shape (n_classes, n_classes)
        class_names : List of class name strings
        save_path   : Where to save the PNG
        normalize   : If True, show row-normalised proportions (0..1)
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[WARN] matplotlib / seaborn not installed — skipping confusion matrix.")
        return

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix   = np.divide(matrix, row_sums, where=row_sums != 0).round(2)
        fmt, vmax = ".2f", 1.0
    else:
        fmt, vmax = "d", matrix.max()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True, fmt=fmt,
        xticklabels=class_names, yticklabels=class_names,
        cmap="Blues", vmin=0, vmax=vmax, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title("Confusion Matrix" + (" (normalised)" if normalize else ""), fontsize=13)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved to {save_path}")


# ---------------------------------------------------------------------------
# Model export
# ---------------------------------------------------------------------------

def export_model(
    weights_path: str,
    formats: list[str] = ("onnx",),
    imgsz: int = 640,
) -> None:
    """
    Export a trained YOLOv8 model to one or more deployment formats.

    Supported formats: 'onnx', 'tflite', 'coreml', 'engine' (TensorRT), 'torchscript'

    Args:
        weights_path: Path to best.pt
        formats     : Iterable of format strings
        imgsz       : Inference image size used during export
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed.")
        return

    model = YOLO(weights_path)
    for fmt in formats:
        print(f"[INFO] Exporting to {fmt} ...")
        model.export(format=fmt, imgsz=imgsz)
        print(f"[OK]   Exported {fmt}")


# ---------------------------------------------------------------------------
# Model complexity
# ---------------------------------------------------------------------------

def count_parameters(weights_path: str) -> None:
    """Print the total and trainable parameter count for a YOLO model."""
    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        print("[ERROR] ultralytics / torch not installed.")
        return

    model    = YOLO(weights_path)
    pt_model = model.model

    total     = sum(p.numel() for p in pt_model.parameters())
    trainable = sum(p.numel() for p in pt_model.parameters() if p.requires_grad)

    print(f"[INFO] Model        : {weights_path}")
    print(f"[INFO] Total params : {total:,}")
    print(f"[INFO] Trainable    : {trainable:,}")
