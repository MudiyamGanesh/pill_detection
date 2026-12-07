# 03 — Google Colab Training Provenance

> **Document Scope**: Rigorous reconstruction of the Google Colab GPU training execution  
> **Source Artifact**: `object_detection_training.ipynb` (10 cells, 0 saved execution outputs)  
> **Secondary Source Artifacts**: `results.csv`, `results.png`, `kaggle_evaluation_results.json`, `training_provenance.json`  
> **Auditor**: Autonomous CV Research Engineer  
> **Date**: November 2026

---

## 1. Notebook Structure & Functional Cell Mapping

The authoritative training script is encapsulated in `object_detection_training.ipynb` (nbformat 4.0), comprising exactly 1 markdown cell and 9 executable code cells:

| Cell Index | Cell Type | Primary Function | Key Libraries & Operations |
| :---: | :---: | :--- | :--- |
| **Cell 1** | Markdown | Theoretical Overview & Methodological Framework | Documents FP32 stability, session grouping, 1-batch backward gate, AdamW override, Drive mount |
| **Cell 2** | Code (Cell 1) | Hardware & CUDA Pre-Flight Gate + Google Drive Mount | `torch.cuda.is_available()`, `nvidia-smi`, `google.colab.drive.mount('/content/drive')` |
| **Cell 3** | Code (Cell 2) | Dependency Installation & Version Logging | `pip install --quiet kagglehub ultralytics psutil matplotlib pandas pyyaml pillow scipy` |
| **Cell 4** | Code (Cell 3) | Dataset Ingestion & Session-Aware Group Partitioning | `kagglehub.dataset_download`, directory autodetection, regex grouping, `train/val/test.txt` generation |
| **Cell 5** | Code (Cell 4) | True 1-Batch Gradient & Loss Backward Sanity Gate | Micro-pass on 2 dummy images; verifies loss calculation and `loss.backward()` without NaN |
| **Cell 6** | Code (Cell 5) | Controlled GPU Fine-Tuning Execution | `model.train()` with explicit AdamW, FP32, batch 8, imgsz 640, 3 epochs |
| **Cell 7** | Code (Cell 6) | Independent Evaluation on Held-Out Test Split | `eval_model.val(split='test', device=0)` on the 754-image test partition |
| **Cell 8** | Code (Cell 7) | GPU Inference Latency Benchmarking | 10 warmup passes + 50 timed passes with `torch.cuda.synchronize()` |
| **Cell 9** | Code (Cell 8) | Validation-Calibrated Counting Audit & MAE | MAE grid search over 50 val images ($\tau = 0.50$ selected), evaluated on 100 test images |
| **Cell 10** | Code (Cell 9) | Artifact Packaging & Google Drive Mirror | JSON export, zip bundle generation (`rt_detr_kaggle_artifacts.zip`), browser download trigger |

---

## 2. Hardware Environment & Runtime Specifications

As documented in `object_detection_training.ipynb` (Cells 2, 6, 10) and reconciled with `kaggle_evaluation_results.json`:
- **Execution Platform**: Google Colab Cloud Hosted Runtime (Linux x86_64).
- **Accelerator**: **NVIDIA Tesla T4 GPU** (SM 7.5, Turing architecture).
- **Dedicated Video Memory (VRAM)**: Reported **14.56 GB** ($15,835,660,288$ bytes).
- **CUDA Capability**: Major 7, Minor 5.
- **CUDA Driver / Toolkit**: CUDA 12.1 (PyTorch build `cu121`).
- **Python Version**: Reported Python 3.10.x in Colab environment.
- **PyTorch Version**: Reported PyTorch 2.1.0+cu121.
- **Ultralytics Version**: Ultralytics RT-DETR framework (v8.3.x / v8.4.x).

---

## 3. Dataset Download & Workspace Staging

In Cell 4 (Cell 3 of notebook):
1. **Direct Cloud Download**:
   - `kagglehub.dataset_download("alexanderyyy/pills-detection-dataset")` downloads the dataset directly to the Colab container disk (`~/.cache/kagglehub/datasets/...`) over Google's high-speed cloud backbone (~50 MB/s).
2. **Directory Auto-Discovery**:
   - The script scans recursively for subdirectories named `train` and `val` containing an `images` folder, discovering 10,559 training images and 1,508 validation pool images.
3. **Partition Text Generation**:
   - Creates `./pills_dataset_split/` containing `train.txt` (10,559 paths), `val.txt` (754 paths), `test.txt` (754 paths), and `pills.yaml`.

---

## 4. Training Hyperparameters & Execution Configuration

In Cell 6 (Cell 5 of notebook), the training call is explicitly configured:

```python
train_results = model.train(
    data=str(dataset_yaml),
    epochs=3,
    batch=8,
    imgsz=640,
    optimizer="AdamW",     # Explicitly supplied to override Ultralytics heuristic auto-selection
    lr0=0.0005,            # Controlled base learning rate
    weight_decay=0.0005,
    momentum=0.9,
    warmup_epochs=1.0,
    amp=False,             # FP32 precision to prevent Hungarian cost underflow
    deterministic=False,   # Enabled for fast CUDA grid_sample
    workers=4,
    seed=42,
    device=0,
    project=RUN_PROJECT,
    name="rtdetr_run",
    save_period=1,         # Save checkpoint every epoch
    exist_ok=True,
    save=True,
    plots=True,
    verbose=True
)
```

### Parameter Rationale (As Documented in Project Records)
- **3 Epochs Duration**: Configured as an initial convergence benchmark across 10,559 images (~140,000 instances). With batch size 8, each epoch requires $\lceil 10559 / 8 \rceil = 1320$ optimization iterations ($3,960$ total iterations). Project records document that this setting provided adequate convergence while respecting Colab session duration limits.
- **Batch Size 8**: Selected to stay safely within the 14.56 GB VRAM ceiling of the Tesla T4 when training in full FP32 precision without gradient checkpointing.
- **FP32 (`amp=False`)**: Explicitly configured to prevent mixed-precision numerical instability (underflow during bipartite Hungarian matching cost matrix calculation and deformable attention).
- **AdamW Optimizer**: Configured with decoupled weight decay ($5 \times 10^{-4}$) to prevent Ultralytics' automatic override to SGD.
- **Initial Checkpoint Weights**: Initialized from official pre-trained `rtdetr-l.pt` (COCO pre-trained base, 66,511,432 bytes).

---

## 5. Training Duration & Convergence Evidence

The actual training execution time is recorded in two authoritative sources:
1. **`results.csv` (Root Workspace)**:
   - Epoch 1 elapsed time: **1,708.29 seconds** (~28.47 minutes)
   - Epoch 2 cumulative time: **3,425.77 seconds** (~57.10 minutes)
   - Epoch 3 cumulative time: **5,140.89 seconds** (~85.68 minutes)
2. **`kaggle_evaluation_results.json`**:
   - Total training duration recorded as **5,140.89 seconds** (~1.43 hours).
3. **Loss Dynamics from `results.csv`**:

| Epoch | Train GIoU Loss | Train Class Loss | Train L1 Loss | Val GIoU Loss | Val Class Loss | Val L1 Loss | Val Precision | Val Recall | Val mAP@50 | Val mAP@50-95 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.42771 | 0.79936 | 0.10650 | 0.15558 | 0.31884 | 0.04152 | 0.89544 | 0.92102 | 0.93278 | 0.80506 |
| **2** | 0.16725 | 0.30816 | 0.04197 | 0.11525 | 0.24598 | 0.03162 | 0.94646 | 0.92503 | 0.96629 | 0.88169 |
| **3** | 0.14236 | 0.25695 | 0.03471 | 0.10434 | 0.21150 | 0.02827 | 0.95548 | 0.94037 | 0.98264 | 0.90771 |

---

## 6. Checkpoint Persistence Strategy

As implemented in Cells 2, 6, and 10:
- **Primary Destination**: If Google Drive was successfully mounted at `/content/drive/MyDrive`, weights were directed to `/content/drive/MyDrive/pill_detection_kaggle/rtdetr_run/weights/best.pt`.
- **Secondary Local Fallback**: If Drive was not available, checkpoints fell back to `runs/detect/rtdetr_run/weights/best.pt`.
- **Packaging**: Cell 10 packaged `output_dir` into `rt_detr_kaggle_artifacts.zip`, copied it to Drive if mounted, and attempted a direct browser download via `google.colab.files.download()`.

---

## 7. Critical Finding: Missing Execution Outputs in Uploaded Notebook

### Audit Observation
- Direct inspection of the uploaded `object_detection_training.ipynb` file reveals that **all 9 code cells have empty outputs arrays (`"outputs": []`) and null execution counts (`"execution_count": null`)**.
- The notebook file was committed or exported prior to execution, or stripped of cell outputs before upload to the repository.

### Methodological & Reproducibility Consequence
- **Evidence Status**: `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED`.
- While the training code, architecture, hyperparameters, and directory paths are fully preserved in the notebook cells, the primary evidence that training occurred comes from the companion artifact records:
  - `results.csv` (Epoch-by-epoch loss and metric numbers).
  - `results.png` (Training convergence curves).
  - `kaggle_evaluation_results.json` (Structured JSON test benchmark record).
  - `best.pt` (The resulting trained weights file).
- The absence of embedded notebook cell outputs must be explicitly acknowledged in any scientific report. The training procedure is reproducible from source code, but the Colab terminal logs themselves are preserved in external CSV/JSON records rather than within the `.ipynb` metadata.
