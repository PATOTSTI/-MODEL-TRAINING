"""
train.py — YOLOv8 Oil Spill Detection Training
================================================
Project : Oil-in-Water Detection (Drone Imagery)
Models  : YOLOv8s / YOLOv8m / YOLOv8l  (small / medium / large)
Author  : <Your Name>

Before running this script, verify your environment with:
    python check_requirements.py

Usage:
    # Small model (default)
    python train.py

    # Medium model
    python train.py --size medium

    # Large model
    python train.py --size large

    # Override any hyperparameter from the CLI
    python train.py --size medium --epochs 150 --batch 8

    # Prepare dataset from zip THEN train
    python train.py --prepare --size small --name oil_v1

    # Resume an interrupted run
    python train.py --size small --resume --name oil_spill_v1

Model size presets (auto-applied unless you override):
    small  → yolov8s.pt  batch=16  imgsz=640   (fastest, ~22 M params)
    medium → yolov8m.pt  batch=8   imgsz=640   (balanced, ~52 M params)
    large  → yolov8l.pt  batch=4   imgsz=640   (most accurate, ~87 M params)
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Model-size presets
# ---------------------------------------------------------------------------

MODEL_PRESETS: dict[str, dict] = {
    "small": {
        "weights": "yolov8s.pt",
        "batch":   16,
        "imgsz":   640,
        "description": "YOLOv8s  — fastest training, ~22 M params",
    },
    "medium": {
        "weights": "yolov8m.pt",
        "batch":   8,
        "imgsz":   640,
        "description": "YOLOv8m  — balanced speed/accuracy, ~52 M params",
    },
    "large": {
        "weights": "yolov8l.pt",
        "batch":   4,
        "imgsz":   640,
        "description": "YOLOv8l  — highest accuracy, ~87 M params",
    },
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 (small/medium/large) for oil-spill detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {k:6s}: {v['description']}" for k, v in MODEL_PRESETS.items()
        ),
    )
    parser.add_argument(
        "--size",
        type=str,
        default="small",
        choices=list(MODEL_PRESETS.keys()),
        help="Model size preset: small | medium | large  (default: small)",
    )
    parser.add_argument("--config",  type=str, default="configs/yolov8_config.yaml",
                        help="Path to the dataset config YAML")
    parser.add_argument("--weights", type=str, default=None,
                        help="Override pretrained weights (default: set by --size)")
    parser.add_argument("--epochs",  type=int, default=None, help="Override epochs in config")
    parser.add_argument("--batch",   type=int, default=None,
                        help="Override batch size (default: set by --size)")
    parser.add_argument("--imgsz",   type=int, default=None,
                        help="Override image size in pixels (default: 640)")
    parser.add_argument("--name",    type=str, default=None,
                        help="Experiment name saved under runs/detect/ "
                             "(default: oil_spill_<size>)")
    parser.add_argument("--resume",  action="store_true", help="Resume from last checkpoint")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Run dataset ingestion before training: finds the zip in dataset_zip/, "
             "handles Roboflow OR flat layout, and copies/splits files to data/",
    )
    parser.add_argument(
        "--zip-dir",
        type=str,
        default="dataset_zip",
        help="Folder containing the dataset .zip (only used with --prepare, default: dataset_zip/)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Dataset preparation (optional --prepare flag)
# ---------------------------------------------------------------------------

def run_prepare(zip_dir: str) -> None:
    """Call scripts/prepare_data.py ingest to extract, split, and stage the dataset."""
    cmd = [
        sys.executable,
        "scripts/prepare_data.py",
        "ingest",
        "--zip-dir", zip_dir,
        "--output",  "data",
    ]
    print("[PREPARE] Running dataset ingestion ...")
    print(f"[PREPARE] Command : {' '.join(cmd)}\n")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print("[ERROR] Dataset preparation failed — aborting training.")
        sys.exit(result.returncode)
    print()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        print(f"[ERROR] Config file not found: {path}")
        sys.exit(1)
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def select_device() -> str:
    if torch.cuda.is_available():
        name    = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[INFO] GPU : {name}  ({vram_gb:.1f} GB VRAM)")
        if vram_gb < 4:
            print("[WARN] < 4 GB VRAM — consider reducing --batch or --imgsz to avoid OOM.")
        elif vram_gb < 8:
            print("[WARN] < 8 GB VRAM — if you see OOM errors, lower --batch.")
        return "cuda:0"
    print("[WARN] No GPU found — training on CPU (very slow).")
    return "cpu"


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace, cfg: dict, device: str,
          preset: dict, run_name: str) -> None:
    epochs   = args.epochs  or cfg.get("epochs",   100)
    batch    = args.batch   or preset["batch"]
    imgsz    = args.imgsz   or cfg.get("imgsz",    640)
    weights  = args.weights or preset["weights"]
    patience = cfg.get("patience", 20)
    workers  = cfg.get("workers",   4)
    cache    = cfg.get("cache",     False)

    print(f"\n[CONFIG] size={args.size}  weights={weights}")
    print(f"[CONFIG] epochs={epochs}  batch={batch}  imgsz={imgsz}  patience={patience}")
    print(f"[CONFIG] config={args.config}  device={device}  name={run_name}\n")

    model = YOLO(weights)

    model.train(
        data       = args.config,
        epochs     = epochs,
        batch      = batch,
        imgsz      = imgsz,
        device     = device,
        patience   = patience,
        workers    = workers,
        cache      = cache,
        name       = run_name,
        pretrained = True,
        resume     = args.resume,
        # Augmentation — tuned for small drone datasets
        hsv_h      = 0.015,
        hsv_s      = 0.7,
        hsv_v      = 0.4,
        degrees    = 10.0,
        flipud     = 0.5,
        fliplr     = 0.5,
        mosaic     = 1.0,
        mixup      = 0.1,
    )


# ---------------------------------------------------------------------------
# Evaluation — always uses the saved best.pt, not the in-memory model
# ---------------------------------------------------------------------------

def evaluate_best(run_name: str, config_path: str) -> None:
    """Load best.pt from disk and evaluate it on the test split."""
    best_pt = Path("runs") / "detect" / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        print(f"[WARN] best.pt not found at {best_pt} — skipping evaluation.")
        return

    print(f"\n[INFO] Evaluating best.pt on test set: {best_pt}")
    best_model = YOLO(str(best_pt))
    metrics    = best_model.val(data=config_path, split="test")
    map50      = metrics.box.map50
    map5095    = metrics.box.map
    print(f"[RESULT] mAP50      : {map50:.4f}  ({map50 * 100:.1f}%)")
    print(f"[RESULT] mAP50-95   : {map5095:.4f}  ({map5095 * 100:.1f}%)")
    return map50


# ---------------------------------------------------------------------------
# Save best weights
# ---------------------------------------------------------------------------

def save_best_weights(run_name: str) -> Path | None:
    src = Path("runs") / "detect" / run_name / "weights" / "best.pt"
    if not src.exists():
        print("[WARN] best.pt not found — weights not copied to models/")
        return None
    dest = Path("models") / f"{run_name}_best.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dest)
    print(f"[INFO] Best weights saved to: {dest}")
    return dest


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args   = parse_args()
    preset = MODEL_PRESETS[args.size]

    # Default experiment name includes the model size for easy tracking
    run_name = args.name or f"oil_spill_{args.size}"

    print("=" * 60)
    print(f"  YOLOv8 Oil Spill Detection  |  {args.size.upper()}")
    print(f"  {preset['description']}")
    print("=" * 60)

    if args.prepare:
        run_prepare(args.zip_dir)

    device = select_device()
    cfg    = load_config(args.config)

    train(args, cfg, device, preset, run_name)
    map50 = evaluate_best(run_name, args.config)
    dest  = save_best_weights(run_name)

    print("\n" + "=" * 60)
    print("[DONE] Training complete.")
    print(f"       Model size   : {args.size}  ({preset['weights']})")
    print(f"       Run folder   : runs/detect/{run_name}/")
    if dest:
        pct = f"  (mAP50 {map50 * 100:.1f}%)" if map50 is not None else ""
        print(f"       Best weights : {dest}{pct}")
    print("=" * 60)


if __name__ == "__main__":
    main()
