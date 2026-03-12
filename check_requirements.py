"""
check_requirements.py — Environment & Dependency Checker
==========================================================
Project : Oil-in-Water Detection (Drone Imagery)
Author  : <Your Name>

Run this BEFORE training to confirm that every dependency is installed,
the GPU is accessible, and the dataset directories are in order.

Usage:
    python check_requirements.py
    python check_requirements.py --config configs/yolov8_config.yaml
    python check_requirements.py --weights yolov8s.pt
"""

import argparse
import importlib
import importlib.metadata
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Result tracker
# ---------------------------------------------------------------------------

PASS  = "[  OK  ]"
FAIL  = "[ FAIL ]"
WARN  = "[ WARN ]"
INFO  = "[ INFO ]"

_results: list[tuple[str, str]] = []   # (status, message)


def record(status: str, message: str) -> None:
    _results.append((status, message))
    print(f"{status} {message}")


# ---------------------------------------------------------------------------
# 1. Python version
# ---------------------------------------------------------------------------

def check_python() -> None:
    print("\n--- Python ---")
    major, minor = sys.version_info[:2]
    version_str  = f"{major}.{minor}.{sys.version_info.micro}"
    if major == 3 and minor >= 9:
        record(PASS, f"Python {version_str}")
    else:
        record(FAIL, f"Python {version_str} — Python 3.9+ is required")


# ---------------------------------------------------------------------------
# 2. Required packages
# ---------------------------------------------------------------------------

REQUIRED_PACKAGES = [
    # (import_name, pip_name, minimum_version_or_None)
    ("torch",         "torch",          "2.0.0"),
    ("torchvision",   "torchvision",    "0.15.0"),
    ("ultralytics",   "ultralytics",    "8.0.0"),
    ("cv2",           "opencv-python",  None),
    ("numpy",         "numpy",          "1.24.0"),
    ("pandas",        "pandas",         "1.5.0"),
    ("matplotlib",    "matplotlib",     "3.6.0"),
    ("seaborn",       "seaborn",        None),
    ("yaml",          "pyyaml",         None),
    ("PIL",           "Pillow",         None),
    ("tqdm",          "tqdm",           None),
    ("tensorboard",   "tensorboard",    None),
    ("scipy",         "scipy",          None),
]


def _version_tuple(v: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in v.split(".")[:3])
    except ValueError:
        return (0,)


def check_packages() -> None:
    print("\n--- Required Packages ---")
    for import_name, pip_name, min_version in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)

            # Try to get installed version
            try:
                installed = importlib.metadata.version(pip_name)
            except importlib.metadata.PackageNotFoundError:
                installed = getattr(mod, "__version__", "unknown")

            if min_version and installed != "unknown":
                if _version_tuple(installed) < _version_tuple(min_version):
                    record(WARN, f"{pip_name} {installed} — minimum {min_version} recommended")
                    continue

            record(PASS, f"{pip_name} {installed}")

        except ImportError:
            record(FAIL, f"{pip_name} — NOT INSTALLED  →  pip install {pip_name}")


# ---------------------------------------------------------------------------
# 3. GPU / CUDA
# ---------------------------------------------------------------------------

def check_gpu() -> None:
    print("\n--- GPU / CUDA ---")
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        torch_version  = torch.__version__
        cuda_version   = torch.version.cuda or "N/A"

        if cuda_available:
            device_count = torch.cuda.device_count()
            for i in range(device_count):
                props  = torch.cuda.get_device_properties(i)
                vram   = props.total_memory / (1024 ** 3)
                record(PASS, f"GPU {i}: {props.name}  |  VRAM: {vram:.1f} GB  |  CUDA {cuda_version}")
            record(INFO, f"PyTorch {torch_version} (CUDA build)")

            # VRAM warning
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb < 4:
                record(WARN, f"Only {vram_gb:.1f} GB VRAM — use batch=4 and imgsz=416")
            elif vram_gb < 8:
                record(WARN, f"{vram_gb:.1f} GB VRAM — use batch=8 to avoid OOM errors")
        else:
            record(WARN, "No CUDA GPU found — training will run on CPU (very slow)")
            record(INFO, f"PyTorch {torch_version}")

    except ImportError:
        record(FAIL, "torch not installed — cannot check GPU")


# ---------------------------------------------------------------------------
# 4. Config file
# ---------------------------------------------------------------------------

def check_config(config_path: str) -> None:
    print("\n--- Config File ---")
    path = Path(config_path)

    if not path.exists():
        record(FAIL, f"Config not found: {path}")
        return
    record(PASS, f"Config found: {path}")

    try:
        import yaml
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)

        # Check required keys
        for key in ("path", "train", "val", "nc", "names"):
            if key in cfg:
                record(PASS, f"  config['{key}'] = {cfg[key]}")
            else:
                record(FAIL, f"  config['{key}'] is MISSING")

        # Check nc matches names
        nc    = cfg.get("nc", 0)
        names = cfg.get("names", {})
        if len(names) != nc:
            record(WARN, f"  'nc' ({nc}) does not match number of names ({len(names)})")
        else:
            record(PASS, f"  nc={nc} matches names list")

    except Exception as exc:
        record(FAIL, f"  Could not parse config: {exc}")


# ---------------------------------------------------------------------------
# 5. Dataset directories
# ---------------------------------------------------------------------------

def check_dataset(config_path: str) -> None:
    print("\n--- Dataset Directories ---")
    path = Path(config_path)
    if not path.exists():
        record(WARN, "Config not found — skipping dataset check")
        return

    try:
        import yaml
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
    except Exception:
        record(WARN, "Cannot parse config — skipping dataset check")
        return

    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = path.parent / root
    root = root.resolve()

    split_keys = {"train": "train", "val": "valid", "test": "test"}
    for split, folder in split_keys.items():
        cfg_key  = "val" if split == "val" else split
        rel_path = cfg.get(cfg_key, f"{folder}/images")
        img_dir  = root / rel_path
        lbl_dir  = img_dir.parent.parent / folder / "labels"

        if not img_dir.exists():
            record(FAIL, f"{split:5s} images dir missing : {img_dir}")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        if len(images) == 0:
            record(WARN, f"{split:5s} images dir is EMPTY  : {img_dir}")
        else:
            record(PASS, f"{split:5s} images: {len(images):4d}  labels: {len(labels):4d}  ({img_dir})")


# ---------------------------------------------------------------------------
# 6. Pretrained weights file
# ---------------------------------------------------------------------------

def check_weights(weights_path: str) -> None:
    print("\n--- Pretrained Weights ---")
    path = Path(weights_path)
    if path.exists():
        size_mb = path.stat().st_size / (1024 ** 2)
        record(PASS, f"Weights found: {path}  ({size_mb:.1f} MB)")
    else:
        record(INFO, f"Weights not found locally: {path}")
        record(INFO, "  Ultralytics will auto-download on first run — this is normal.")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary() -> None:
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)

    failures = [msg for status, msg in _results if status == FAIL]
    warnings = [msg for status, msg in _results if status == WARN]

    total = len(_results)
    ok    = sum(1 for s, _ in _results if s == PASS)

    print(f"  Passed  : {ok}")
    print(f"  Warnings: {len(warnings)}")
    print(f"  Failed  : {len(failures)}")
    print()

    if failures:
        print("ACTION REQUIRED — fix these before training:")
        for msg in failures:
            print(f"  {FAIL} {msg}")
        print()

    if warnings:
        print("Warnings (review before training):")
        for msg in warnings:
            print(f"  {WARN} {msg}")
        print()

    if not failures:
        print("  Environment is ready. You can run:  python train.py")
    else:
        print("  Environment is NOT ready. Resolve the failures above first.")

    print("=" * 60)
    return len(failures)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check environment requirements before training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/yolov8_config.yaml",
        help="Path to the YOLOv8 config YAML (default: configs/yolov8_config.yaml)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8s.pt",
        help="Path to pretrained weights file (default: yolov8s.pt)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  YOLOv8s — Requirements Checker")
    print("=" * 60)

    check_python()
    check_packages()
    check_gpu()
    check_config(args.config)
    check_dataset(args.config)
    check_weights(args.weights)

    failures = print_summary()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
