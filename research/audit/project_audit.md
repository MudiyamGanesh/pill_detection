# Research Project & Repository Audit

> **Target**: Pill Detection — RT-DETR-L Real-Time Object Detection System  
> **Auditor**: Autonomous Research Engineer  
> **Date**: November 2026  
> **Repository Root**: `E:\wrkspc\PILL DETECTION`  
> **Dataset**: Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`)

---

## 1. Authoritative Repository Artifacts

| Component | Path / Location | Checksum / Details | Integrity Status |
| :--- | :--- | :--- | :--- |
| **Fine-Tuned Production Model** | `best.pt` | `6EA7E209BD6C670E6EDD06D71E4C61D53B64C4C40BC4408E57B2799CC1338493` | **Verified** (63.15 MB, 32M-param RT-DETR-L) |
| **Pretrained Base Weights** | `rtdetr-l.pt` | `6DE60B10D4BC566F00CDA0F5B4D64AFE4B66D48DC9695D2171EFFB7859D8E73F` | **Verified** (63.43 MB, COCO base) |
| **Kaggle Evaluation Record** | `kaggle_evaluation_results.json` | 0.9892 mAP50, 0.9510 mAP50-95, 0.27 MAE | **Verified** (Evaluated on 754 held-out test images) |
| **Dataset Manifest** | `dataset_manifest.json` | 12,067 images, 139,972 boxes | **Verified** (Session-aware cluster grouping) |
| **Backend API Host** | `server.py` | FastAPI, Pure RT-DETR default, decomposed latency | **Active** (Fully functional, untouched) |
| **Frontend Web App** | `frontend/dist/` | Compiled Vite SPA, Hardware-Accelerated `<canvas>` | **Active** (Fully functional, untouched) |

---

## 2. Dataset Structure Reconciliation

The project is configured for the **Kaggle Pills Detection Dataset** (`alexanderyyy/pills-detection-dataset`):

```
pills_dataset_split/
├── train/ -> 10,559 images (122,480 bounding boxes)
├── val/   ->    754 images (  8,746 bounding boxes)
└── test/  ->    754 images (  8,746 bounding boxes)
Total:        12,067 images (139,972 bounding boxes)
```

- **Bounding Boxes**: Checked across 139,972 annotations. All coordinates are normalized in DETR format `[x_center, y_center, width, height]`. 100% belong to class index `0` (`pill`). Zero negative coordinates or dimensions $> 1.0$.
- **Completeness**: 100% alignment between images and label files; zero orphaned files.
- **Independence**: The validation and test splits were extracted using session-aware cluster grouping, ensuring zero video-frame or temporal overlap between splits.

---

## 3. Training & Provenance Verification

- **Production Checkpoint**: `best.pt`
- **Architecture**: Real-Time Detection Transformer Large (RT-DETR-L) with ResNet-50-vd backbone and deformable hybrid encoder.
- **Hardware**: NVIDIA Tesla T4 GPU (14.56 GB VRAM) on Linux 6.6.
- **Hyperparameters**:
  - Epochs: 3
  - Batch size: 8
  - Image size: $640 \times 640$
  - Optimizer: AdamW (`initial_lr=0.0005`, `weight_decay=0.0001`)
  - Precision mode: FP32 (`amp=False` to prevent Hungarian matching cost underflow)
  - Loss formulation: GIoU Loss + L1 Bounding Box Loss + Focal Classification Loss
  - Total training time: 5,140.89 seconds (~85.7 minutes)

---

## 4. Inference Pipeline Trace

The model inference flow in `server.py` was mapped end-to-end:

1. **Preprocessing**: File read, format validation (PNG, JPG, WEBP $\le 20$ MB), Pillow conversion to RGB, letterbox resize to $640 \times 640$.
2. **Model Forward Pass**: `RTDETR.predict(pil_img, conf=effective_conf, device=device)`. Set prediction queries computed via Hungarian bipartite matching.
3. **Pipeline Routing**:
   - **Pure RT-DETR (Default)**: Set prediction queries directly filtered by confidence threshold ($\tau = 0.50$ default).
   - **Diagnostic NMS**: Greedy IoU cutoff ($\text{IoU} \ge 0.45$) applied for comparative duplicate audit.
   - **Diagnostic Soft-NMS**: Continuous Gaussian decay ($\sigma = 0.5$) applied for cluster ablation.
4. **Confidence Stratification**: Predictions classified into High ($\ge 70\%$), Medium ($40\% - 69\%$), and Low/Review ($< 40\%$).
5. **Presentation**: Rendered directly onto an HTML5 `<canvas>` matching exact image dimensions with zero floating DOM offsets.
