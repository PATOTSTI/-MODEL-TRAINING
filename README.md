# Oil-in-Water Detection — YOLOv8 Thesis Project

Drone-imagery object detection pipeline for oil spill identification using **YOLOv8** (Ultralytics).
Supports **small**, **medium**, and **large** model variants with one flag.

---

## Step 1 — Project Folder Structure

```
Thesis/
├── configs/
│   └── yolov8_config.yaml   ← Dataset paths, class names, training hyperparameters
├── data/                    ← Auto-created after running --prepare
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── dataset_zip/             ← Drop your Roboflow .zip here
├── experiments/             ← Notes, comparison tables, ablation studies
├── logs/                    ← Training curves, confusion matrices
├── models/                  ← Exported best.pt checkpoints (archived here)
├── notebooks/               ← Exploratory Jupyter notebooks
├── scripts/
│   └── prepare_data.py      ← Dataset ingestion, splitting, verification
├── utils/
│   └── helpers.py           ← Shared utilities (seed, plots, export)
├── train.py                 ← Main training entry point
├── check_requirements.py    ← Environment checker — run this first
└── requirements.txt
```

---

## Step 2 — Environment Setup

### 2.1 Create and activate a virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2.2 Install PyTorch with CUDA

Check your CUDA version with `nvcc --version`, then pick the matching wheel from https://pytorch.org/get-started/locally/

```powershell
# CUDA 12.1 (RTX 30/40 series — most common)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2.3 Install all other dependencies

```powershell
pip install -r requirements.txt
```

### 2.4 Verify your environment

```powershell
python check_requirements.py
```

---

## Step 3 — Dataset Preparation (Roboflow)

### 3.1 Export from Roboflow

1. Open your Roboflow project.
2. Click **Export Dataset**.
3. Choose format: **YOLOv8** (this gives you `.txt` label files in YOLO format).
4. Click **Download zip to computer**.
5. Drop the downloaded `.zip` into the `dataset_zip/` folder.

> Your zip will typically contain `train/`, `valid/`, `test/` folders plus a `data.yaml`.
> The ingest script detects this automatically and copies splits as-is.

### 3.2 Ingest the dataset

```powershell
python scripts/prepare_data.py ingest
```

This will:
- Detect whether the zip is a **Roboflow pre-split** zip or a **flat** zip.
- **Roboflow zip** → copies `train/valid/test` exactly as exported (no re-split).
- **Flat zip** → auto-splits 70% train / 20% valid / 10% test.
- Writes everything to `data/`.

### 3.3 Verify the dataset

```powershell
python scripts/prepare_data.py verify --data data
```

### 3.4 Check class distribution

```powershell
python scripts/prepare_data.py stats --data data --names oil_spill
```

### Label format (for reference)

Each `.txt` file has one line per bounding box:
```
<class_id> <x_center> <y_center> <width> <height>
```
All values are **normalised to [0, 1]**. Roboflow exports these automatically.

---

## Step 4 — Configuration File

`configs/yolov8_config.yaml` controls dataset paths, class names, and default hyperparameters.
Key fields:

```yaml
nc: 1
names:
  0: oil_spill

imgsz:    640    # image resolution
batch:    16     # images per step (reduce if OOM)
epochs:   100
patience: 20     # early-stop epochs
workers:  4      # DataLoader threads (set 0 on Windows if errors)
cache:    false  # cache in RAM (set true if dataset < 4 GB)
```

> **Class note:** `clean_water` is background — images without oil simply have an empty `.txt`.
> Only add extra class names here if you labelled them explicitly in Roboflow.

---

## Step 5 — Training

### Model size presets

| Size   | Weights      | Default batch | Params  | When to use                   |
|--------|--------------|---------------|---------|-------------------------------|
| small  | yolov8s.pt   | 16            | ~22 M   | Fast prototyping, low VRAM    |
| medium | yolov8m.pt   | 8             | ~52 M   | Good balance, 8+ GB VRAM      |
| large  | yolov8l.pt   | 4             | ~87 M   | Best accuracy, 12+ GB VRAM    |

### Run training

```powershell
# Prepare data + train small model (recommended first run)
python train.py --prepare --size small --name oil_v1_small

# Train medium model (after data is already in data/)
python train.py --size medium --name oil_v1_medium

# Train large model
python train.py --size large --name oil_v1_large
```

### Override specific hyperparameters

```powershell
# Change epochs and batch manually
python train.py --size medium --epochs 150 --batch 4 --name oil_v2

# Change image size (lower imgsz = less VRAM, less detail)
python train.py --size small --imgsz 416 --name oil_low_vram

# Resume an interrupted run
python train.py --size medium --resume --name oil_v1_medium
```

### How to change RAM / VRAM usage

| Parameter   | Effect                                          | How to change          |
|-------------|------------------------------------------------|------------------------|
| `--batch`   | More images per step → more VRAM used          | `--batch 4` to reduce  |
| `--imgsz`   | Larger images → more VRAM + more detail        | `--imgsz 416` to reduce|
| `cache`     | Caches images in system RAM (not VRAM)         | Set `cache: true` in YAML |
| `--workers` | More CPU threads for loading data              | Reduce to `0` if errors|

**VRAM guide:**

| Your GPU VRAM | Recommended settings          |
|---------------|-------------------------------|
| < 4 GB        | `--size small --batch 4 --imgsz 416` |
| 4–6 GB        | `--size small --batch 8 --imgsz 640` |
| 6–8 GB        | `--size small --batch 16` or `--size medium --batch 4` |
| 8–12 GB       | `--size medium --batch 8`     |
| 12+ GB        | `--size large --batch 8`      |

---

## Step 6 — Where results are saved

| Location | Contents |
|----------|----------|
| `runs/detect/<name>/` | Full Ultralytics output: weights, plots, metrics CSV |
| `runs/detect/<name>/weights/best.pt` | Best model checkpoint (use for inference) |
| `runs/detect/<name>/weights/last.pt` | Last epoch checkpoint |
| `runs/detect/<name>/results.csv` | Per-epoch loss and mAP values |
| `models/<name>_best.pt` | Copy of best.pt with mAP in console output |

The final console output shows the **model percentage (mAP50)**:
```
Best weights : models/oil_v1_small_best.pt  (mAP50 87.3%)
```

Visualise training curves after training:

```python
from utils.helpers import plot_training_curves
plot_training_curves("runs/detect/oil_v1_small/results.csv", save_dir="logs")
```

---

## Step 7 — Best Practices

### Choosing model size for your thesis

- Start with **small** — it trains fast and gives a solid baseline.
- Then try **medium** and **large** to compare mAP50.
- Record results in `experiments/` for your thesis comparison table.

### Organising experiments

- Name each run descriptively: `oil_v1_small`, `oil_v1_medium`, `oil_v1_large`.
- Keep a markdown table in `experiments/` with: name, model size, mAP50, mAP50-95, batch, epochs, notes.
- Never overwrite `models/<name>_best.pt` — archive every run.

### Saving and using models

- `best.pt` is saved automatically by Ultralytics — always use it for inference, never `last.pt`.
- Export to ONNX for deployment:
  ```python
  from utils.helpers import export_model
  export_model("models/oil_v1_small_best.pt")
  ```

### Handling small datasets (< 500 images)

| Problem | Remedy |
|---------|--------|
| Overfitting | Lower `epochs`, raise `patience`, consider dropout |
| Too few samples | Current augmentation (`mosaic=1.0`, `mixup=0.1`, `flipud=0.5`) already helps |
| Class imbalance | Collect more oil-spill images or use Roboflow augmentation |
| Better baseline | Always start from pretrained weights (`yolov8s.pt` etc.) |

### Common errors

| Error | Fix |
|-------|-----|
| `CUDA out of memory` | Reduce `--batch` or `--imgsz` |
| `No such file: data/train/images` | Run `scripts/prepare_data.py verify` |
| mAP stuck at 0 | Verify label class IDs match `nc` in YAML (must be 0-indexed) |
| Very low recall | Check label normalisation — values must be in [0, 1] |
| Workers error on Windows | Set `workers: 0` in `configs/yolov8_config.yaml` |
