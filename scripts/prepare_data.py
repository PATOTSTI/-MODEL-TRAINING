"""
scripts/prepare_data.py
========================
Dataset preparation utilities for YOLOv8 oil-spill detection.

This script helps you:
  1. Ingest a dataset ZIP (drop it in dataset_zip/, run ingest, done).
     - Roboflow YOLOv8 zips (already split into train/valid/test) are copied as-is.
     - Flat zips (all images in one folder) are auto-split 70/20/10.
  2. Split a flat image+label dataset into train / valid / test sets.
  3. Verify that every image has a corresponding label file (and vice-versa).
  4. Generate a quick summary of class distribution across splits.

Usage:
    # ---------------------------------------------------------------
    # RECOMMENDED WORKFLOW  (Roboflow ZIP or flat ZIP)
    # ---------------------------------------------------------------
    # 1. Export from Roboflow → "YOLOv8" format → download .zip
    # 2. Drop the .zip into the  dataset_zip/  folder.
    # 3. Run:
    #      python scripts/prepare_data.py ingest
    #    → auto-detects Roboflow layout (already split) OR flat layout,
    #      and writes everything to data/
    #
    # Or run train.py with --prepare to do both steps at once:
    #      python train.py --prepare

    # ---------------------------------------------------------------
    # Manual split (images + labels already unpacked elsewhere)
    # ---------------------------------------------------------------
    python scripts/prepare_data.py split \
        --images raw_data/images \
        --labels raw_data/labels \
        --output  data \
        --ratio   0.7 0.2 0.1

    # Verify an already-split dataset
    python scripts/prepare_data.py verify --data data

    # Show class statistics
    python scripts/prepare_data.py stats --data data --names oil_spill
"""

import argparse
import random
import shutil
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
ROBOFLOW_SPLITS = ("train", "valid", "test")


def get_image_files(directory: Path) -> list[Path]:
    return sorted([p for p in directory.iterdir() if p.suffix.lower() in IMG_EXTS])


def label_path_for(image_path: Path, labels_dir: Path) -> Path:
    return labels_dir / (image_path.stem + ".txt")


def _wipe_dir(directory: Path) -> None:
    """Remove all files inside a directory (keeps the dir itself)."""
    for f in directory.iterdir():
        if f.is_file():
            f.unlink()


def _copy_split(img_list: list[Path], src_labels_dir: Path,
                img_dest: Path, lbl_dest: Path) -> int:
    """Copy images + their labels into dest dirs. Returns count of missing labels."""
    img_dest.mkdir(parents=True, exist_ok=True)
    lbl_dest.mkdir(parents=True, exist_ok=True)
    _wipe_dir(img_dest)
    _wipe_dir(lbl_dest)

    missing = 0
    for img_path in img_list:
        lbl_path = label_path_for(img_path, src_labels_dir)
        shutil.copy2(img_path, img_dest / img_path.name)
        if lbl_path.exists():
            shutil.copy2(lbl_path, lbl_dest / lbl_path.name)
        else:
            (lbl_dest / (img_path.stem + ".txt")).touch()
            missing += 1
    return missing


# ---------------------------------------------------------------------------
# Roboflow layout detection
# ---------------------------------------------------------------------------

def _is_roboflow_layout(root: Path) -> bool:
    """Return True if the extracted archive already contains train/valid/test splits.

    Roboflow YOLOv8 exports look like:
        <root>/train/images/  + <root>/train/labels/
        <root>/valid/images/  + <root>/valid/labels/
        <root>/test/images/   + <root>/test/labels/   (optional)
    At least train + valid must both have an images/ sub-folder.
    """
    candidates = list(root.iterdir()) + [root]
    for base in candidates:
        if not base.is_dir():
            continue
        has_train = (base / "train" / "images").is_dir()
        has_valid = (base / "valid" / "images").is_dir()
        if has_train and has_valid:
            return True
    return False


def _find_roboflow_root(root: Path) -> Path:
    """Return the directory that actually contains train/valid/test folders."""
    for base in [root] + list(root.iterdir()):
        if not base.is_dir():
            continue
        if (base / "train" / "images").is_dir() and (base / "valid" / "images").is_dir():
            return base
    return root


def _ingest_roboflow(rf_root: Path, output_dir: Path) -> None:
    """Copy a pre-split Roboflow dataset directly into data/ without re-splitting."""
    print("[INFO] Roboflow layout detected — copying splits as-is (no re-split).")

    data_yaml = rf_root / "data.yaml"
    if data_yaml.exists():
        dest_yaml = output_dir / "data.yaml"
        shutil.copy2(data_yaml, dest_yaml)
        print(f"[INFO] data.yaml copied to {dest_yaml}")

    total_imgs = 0
    for split in ROBOFLOW_SPLITS:
        src_img = rf_root / split / "images"
        src_lbl = rf_root / split / "labels"

        if not src_img.exists():
            if split == "test":
                print(f"[INFO] No test split found in zip — skipping.")
            else:
                print(f"[WARN] Expected {src_img} but it does not exist — skipping.")
            continue

        dst_img = output_dir / split / "images"
        dst_lbl = output_dir / split / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        _wipe_dir(dst_img)
        if dst_lbl.exists():
            _wipe_dir(dst_lbl)

        imgs = get_image_files(src_img)
        for img in imgs:
            shutil.copy2(img, dst_img / img.name)

        missing = 0
        if src_lbl.exists():
            for lbl in src_lbl.glob("*.txt"):
                shutil.copy2(lbl, dst_lbl / lbl.name)
            # create empty labels for images with no annotation
            img_stems = {i.stem for i in imgs}
            lbl_stems = {l.stem for l in dst_lbl.glob("*.txt")}
            for stem in img_stems - lbl_stems:
                (dst_lbl / (stem + ".txt")).touch()
                missing += 1
        else:
            for img in imgs:
                (dst_lbl / (img.stem + ".txt")).touch()
            missing = len(imgs)

        total_imgs += len(imgs)
        print(f"[OK]  {split:5s} → {len(imgs)} images  ({dst_img.resolve()})")
        if missing:
            print(f"      [WARN] {missing} images had no label → empty .txt created")

    print(f"\n[DONE] Roboflow dataset copied.  Total images: {total_imgs}")
    print(f"       Data root : {output_dir.resolve()}")
    print(f"       Next step : python train.py")


# ---------------------------------------------------------------------------
# Flat layout helpers (original logic, kept intact)
# ---------------------------------------------------------------------------

def _find_flat_dataset_dirs(root: Path) -> tuple[Path, Path]:
    """Locate images/ and labels/ inside a flat (non-split) archive.

    Handles:
      Layout A  — root/images/  + root/labels/
      Layout B  — root/<any>/images/  + root/<any>/labels/
      Layout C  — flat root (images and .txt labels mixed together)
    """
    img_dirs = sorted([p for p in root.rglob("images") if p.is_dir()],
                      key=lambda p: len(p.parts))
    lbl_dirs = sorted([p for p in root.rglob("labels") if p.is_dir()],
                      key=lambda p: len(p.parts))

    if img_dirs and lbl_dirs:
        return img_dirs[0], lbl_dirs[0]

    print("[INFO] No separate images/ / labels/ dirs found — assuming flat layout.")
    return root, root


# ---------------------------------------------------------------------------
# Ingest command  (zip → detect layout → copy/split → data/)
# ---------------------------------------------------------------------------

def cmd_ingest(args: argparse.Namespace) -> None:
    zip_dir    = Path(args.zip_dir)
    output_dir = Path(args.output)

    # ------------------------------------------------------------------ #
    # 1. Locate the zip file
    # ------------------------------------------------------------------ #
    zip_files = sorted(zip_dir.glob("*.zip"))
    if not zip_files:
        print(f"[ERROR] No .zip file found in: {zip_dir.resolve()}")
        print(f"        Drop your dataset zip into the '{zip_dir}/' folder, then re-run.")
        sys.exit(1)
    if len(zip_files) > 1:
        print(f"[WARN]  Multiple zips found — using the first: {zip_files[0].name}")
    zip_path = zip_files[0]
    print(f"[INFO] Zip file   : {zip_path.resolve()}")

    # ------------------------------------------------------------------ #
    # 2. Extract to a temporary directory
    # ------------------------------------------------------------------ #
    with tempfile.TemporaryDirectory(prefix="yolo_ingest_") as tmp_str:
        tmp_path = Path(tmp_str)
        print("[INFO] Extracting ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)

        # ------------------------------------------------------------------ #
        # 3. Decide which ingest path to take
        # ------------------------------------------------------------------ #
        if _is_roboflow_layout(tmp_path):
            rf_root = _find_roboflow_root(tmp_path)
            _ingest_roboflow(rf_root, output_dir)
            return

        # ------------------------------------------------------------------ #
        # 4. Flat layout — auto-split
        # ------------------------------------------------------------------ #
        print("[INFO] Flat layout detected — applying auto-split.")
        images_dir, labels_dir = _find_flat_dataset_dirs(tmp_path)
        print(f"[INFO] Images dir : {images_dir.relative_to(tmp_path)}")
        print(f"[INFO] Labels dir : {labels_dir.relative_to(tmp_path)}")

        train_r, val_r, test_r = args.ratio
        if abs(train_r + val_r + test_r - 1.0) >= 1e-6:
            print("[ERROR] Split ratios must sum to 1.0")
            sys.exit(1)

        images = get_image_files(images_dir)
        if not images:
            print(f"[ERROR] No images found under: {images_dir}")
            sys.exit(1)

        random.seed(42)
        random.shuffle(images)

        n       = len(images)
        n_train = int(n * train_r)
        n_val   = int(n * val_r)

        splits = {
            "train": images[:n_train],
            "valid": images[n_train : n_train + n_val],
            "test":  images[n_train + n_val :],
        }

        print(f"\n[INFO] Total images : {n}")
        print(f"[INFO] Train        : {len(splits['train'])}")
        print(f"[INFO] Valid        : {len(splits['valid'])}")
        print(f"[INFO] Test         : {len(splits['test'])}")
        print()

        for split, img_list in splits.items():
            img_dest = output_dir / split / "images"
            lbl_dest = output_dir / split / "labels"
            missing  = _copy_split(img_list, labels_dir, img_dest, lbl_dest)
            print(f"[OK]  {split:5s} → {img_dest.resolve()}")
            if missing:
                print(f"      [WARN] {missing} images had no label → empty .txt created")

    print("\n[DONE] Dataset ingested and split. Ready for training.")
    print(f"       Data root  : {output_dir.resolve()}")
    print(f"       Next step  : python train.py")


# ---------------------------------------------------------------------------
# Split command
# ---------------------------------------------------------------------------

def cmd_split(args: argparse.Namespace) -> None:
    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    output_dir = Path(args.output)

    train_r, val_r, test_r = args.ratio
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6, "Ratios must sum to 1.0"

    images = get_image_files(images_dir)
    if not images:
        print(f"[ERROR] No images found in: {images_dir}")
        sys.exit(1)

    random.seed(42)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_r)
    n_val   = int(n * val_r)

    splits = {
        "train": images[:n_train],
        "valid": images[n_train : n_train + n_val],
        "test":  images[n_train + n_val :],
    }

    print(f"[INFO] Total images : {n}")
    print(f"[INFO] Train        : {len(splits['train'])}")
    print(f"[INFO] Valid        : {len(splits['valid'])}")
    print(f"[INFO] Test         : {len(splits['test'])}")
    print()

    for split, img_list in splits.items():
        img_dest = output_dir / split / "images"
        lbl_dest = output_dir / split / "labels"
        missing  = _copy_split(img_list, labels_dir, img_dest, lbl_dest)
        print(f"[OK] {split:5s} — copied {len(img_list)} images to {img_dest}")
        if missing:
            print(f"     [WARN] {missing} images had no label → empty .txt created")

    print("\n[DONE] Dataset split complete.")


# ---------------------------------------------------------------------------
# Verify command
# ---------------------------------------------------------------------------

def cmd_verify(args: argparse.Namespace) -> None:
    data_dir  = Path(args.data)
    has_error = False

    for split in ("train", "valid", "test"):
        img_dir = data_dir / split / "images"
        lbl_dir = data_dir / split / "labels"

        if not img_dir.exists():
            print(f"[WARN] Missing directory: {img_dir}")
            continue

        images = get_image_files(img_dir)
        labels = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}

        orphan_imgs = img_stems - lbl_stems
        orphan_lbls = lbl_stems - img_stems

        status = "OK" if not (orphan_imgs or orphan_lbls) else "ISSUES FOUND"
        print(f"[{status}] {split}: {len(images)} images, {len(labels)} labels")

        for stem in sorted(orphan_imgs):
            print(f"  [WARN] No label for image : {stem}")
            has_error = True
        for stem in sorted(orphan_lbls):
            print(f"  [WARN] No image for label : {stem}")
            has_error = True

    if not has_error:
        print("\n[DONE] All splits verified — no issues found.")
    else:
        print("\n[DONE] Verification complete — review warnings above.")


# ---------------------------------------------------------------------------
# Stats command
# ---------------------------------------------------------------------------

def cmd_stats(args: argparse.Namespace) -> None:
    data_dir    = Path(args.data)
    class_names = args.names if args.names else []

    total_counter: Counter = Counter()

    for split in ("train", "valid", "test"):
        lbl_dir = data_dir / split / "labels"
        if not lbl_dir.exists():
            continue

        split_counter: Counter = Counter()
        for lbl_file in lbl_dir.glob("*.txt"):
            for line in lbl_file.read_text().splitlines():
                line = line.strip()
                if line:
                    class_id = int(line.split()[0])
                    split_counter[class_id] += 1

        total_counter += split_counter

        print(f"\n[{split.upper()}] Class distribution:")
        for cls_id, count in sorted(split_counter.items()):
            name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
            print(f"  {cls_id:3d}  {name:<20s}  {count:6d} annotations")

    print(f"\n[TOTAL] All splits combined:")
    for cls_id, count in sorted(total_counter.items()):
        name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        print(f"  {cls_id:3d}  {name:<20s}  {count:6d} annotations")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dataset preparation for YOLOv8 oil-spill detection")
    sub    = parser.add_subparsers(dest="command", required=True)

    # ingest
    ip = sub.add_parser(
        "ingest",
        help="Extract a dataset ZIP (Roboflow or flat), copy/split into data/",
    )
    ip.add_argument(
        "--zip-dir",
        default="dataset_zip",
        help="Folder containing the dataset .zip file (default: dataset_zip/)",
    )
    ip.add_argument(
        "--output",
        default="data",
        help="Output root directory: train/valid/test will be created here (default: data)",
    )
    ip.add_argument(
        "--ratio",
        nargs=3,
        type=float,
        default=[0.7, 0.2, 0.1],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Train/valid/test split ratios — only used for flat (non-Roboflow) zips (default: 0.7 0.2 0.1)",
    )

    # split
    sp = sub.add_parser("split", help="Split raw dataset into train/valid/test")
    sp.add_argument("--images", required=True, help="Directory with source images")
    sp.add_argument("--labels", required=True, help="Directory with source YOLO .txt labels")
    sp.add_argument("--output", default="data",  help="Output root directory (default: data)")
    sp.add_argument("--ratio",  nargs=3, type=float, default=[0.7, 0.2, 0.1],
                    metavar=("TRAIN", "VAL", "TEST"), help="Split ratios (default: 0.7 0.2 0.1)")

    # verify
    vp = sub.add_parser("verify", help="Verify image-label pairing across splits")
    vp.add_argument("--data", default="data", help="Root data directory (default: data)")

    # stats
    stp = sub.add_parser("stats", help="Show per-class annotation statistics")
    stp.add_argument("--data",  default="data", help="Root data directory (default: data)")
    stp.add_argument("--names", nargs="*", help="Class names in index order (e.g. oil_spill)")

    return parser


def main() -> None:
    parser  = build_parser()
    args    = parser.parse_args()

    dispatch = {"ingest": cmd_ingest, "split": cmd_split, "verify": cmd_verify, "stats": cmd_stats}
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
