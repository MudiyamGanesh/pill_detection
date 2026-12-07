# 01 — Project Technical Overview

> **Project Name**: Pill Detection  
> **Architecture**: Real-Time Detection Transformer Large (RT-DETR-L)  
> **Dataset**: `alexanderyyy/pills-detection-dataset` (Kaggle)  
> **Primary Checkpoint**: `best.pt` (Size: 66,212,797 bytes, SHA-256: `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa`)  
> **Training Platform**: Google Colab (Reported GPU: NVIDIA Tesla T4)  
> **Auditor**: Autonomous CV Research Engineer  
> **Date**: November 2026

---

## 1. Project Purpose & Problem Definition

### Purpose
The **Pill Detection** project is designed to provide automated, high-precision visual object detection and instance counting for pharmaceutical pills in diverse physical presentations, including blister packs, counting trays, and loose arrangements on flat surfaces. The goal is to act as an auditable visual decision-support tool for medication verification workflows, package counting, and packaging quality control.

### Problem Definition
Automating visual pill counting presents specific computer-vision challenges:
1. **Dense Clustering & Physical Contact**: In blister packs and counting trays, pills physically touch or partially overlap. Their bounding boxes exhibit significant Intersection-over-Union ($\text{IoU} \approx 0.40 - 0.55$).
2. **Failure of Heuristic Non-Maximum Suppression (NMS)**: Conventional one-stage and two-stage convolutional detectors (e.g., YOLO, Faster R-CNN) produce redundant bounding-box proposals that must be filtered using greedy NMS. When adjacent distinct objects share high bounding-box overlap, greedy NMS erroneously suppresses legitimate neighboring pills, leading to severe undercounting.
3. **Environmental Variability**: Blister packaging introduces specular foil reflections, transparent plastic domes, varied tabletop backgrounds, and diverse illumination angles that can generate false-positive proposals or obscure pill margins.
4. **Data Leakage in Academic Benchmarks**: Previous prototype evaluations often sampled frames from continuous video sequences at short temporal intervals, causing severe train-to-test data leakage that produced artificially inflated performance metrics without proving generalization to independent sessions.

---

## 2. System Scope & Functional Boundaries

### In-Scope Capabilities
- **Single-Class Bounding-Box Detection**: Locates visible instances of the single class `pill` (Class ID `0`).
- **Direct End-to-End Set Prediction**: Formulates detection as a direct set-prediction problem using bipartite Hungarian matching, eliminating the need for heuristic NMS in dense pill counting.
- **Instance Counting with Calibrated Thresholding**: Aggregates predicted bounding boxes passing a validation-calibrated confidence threshold ($\tau = 0.50$) to produce an automated total count.
- **Diagnostic Post-Processing Audits**: The application implements comparative toggles between native Pure RT-DETR (default), Standard Greedy NMS ($\text{IoU} \ge 0.45$), and Soft-NMS (Gaussian continuous decay, $\sigma = 0.5$) to inspect duplicate suppression behavior.
- **Confidence Stratification & Visual Review**: Categorizes predictions into High ($\ge 70\%$), Medium ($40\% - 69\%$), and Low/Review ($< 40\%$) tiers, rendering color-coded bounding boxes and badges on an HTML5 canvas.
- **Stage-Wise Latency Reporting**: Reports decomposed latency ($t_{\text{pre}}$, $t_{\text{infer}}$, $t_{\text{post}}$, $t_{\text{total}}$) for individual image evaluations.

### Out-of-Scope / Excluded Capabilities
- **Chemical or Active Pharmaceutical Ingredient (API) Identification**: The system does not identify chemical compounds, spectrometry, or pharmacodynamics.
- **NDC / National Drug Code Recognition**: The system does not read or cross-reference National Drug Codes.
- **Imprint, Scoring, or Debossing Character Recognition**: Bounding boxes detect physical pill presence; text/imprint recognition is not implemented.
- **Autonomous Outpatient Dispensing**: The software is strictly an assistive visual inspection tool; final medication dispensing requires mandatory licensed human pharmacist oversight.
- **Continuous 30+ FPS Live Video Streaming**: Inference on host CPU hardware (~1.3 s) is designed for still-image uploads, not real-time video streaming.

---

## 3. Model Architecture

The core detector is **RT-DETR-L (Real-Time Detection Transformer Large)** developed by Baidu/Ultralytics:

```
[Input Image (640x640x3)]
         │
         ▼
[ResNet-50-vd Backbone] ──> Multi-scale Feature Maps (S3, S4, S5)
         │
         ▼
[Efficient Hybrid Encoder]
   ├── Intra-Scale Feature Interaction (AIFI - Single-scale Transformer)
   └── Cross-Scale Feature Fusion (CCFM - Feature Pyramid / Path Aggregation)
         │
         ▼
[Transformer Decoder]
   ├── 300 Learnable / Content-Driven Object Queries
   └── Multi-Head Cross-Attention with Bipartite Hungarian Loss
         │
         ▼
[Prediction Heads] ──> Class Logits (1 class) + Normalized Box Coordinates [x, y, w, h]
```

### Key Architectural Characteristics
- **Parameters**: Approximately 32.0 million trainable parameters.
- **Backbone**: ResNet-50-vd pre-trained on ImageNet/COCO, producing feature maps at strides 8, 16, and 32.
- **Hybrid Deformable Encoder**: Decouples intra-scale self-attention (applied only to high-level S5 feature maps to reduce quadratic computational complexity) from cross-scale feature fusion (CCFM).
- **Decoder Queries**: 300 queries evaluated in parallel without autoregression.
- **Loss Function**: Linear combination of Generalized IoU (GIoU) loss, L1 box loss, and Focal classification loss optimized via Hungarian matching:
  $$\mathcal{L}_{\text{Hungarian}} = \lambda_{\text{cls}} \mathcal{L}_{\text{focal}}(c, \hat{c}) + \lambda_{\text{L1}} \|\boldsymbol{b} - \hat{\boldsymbol{b}}\|_1 + \lambda_{\text{giou}} \mathcal{L}_{\text{GIoU}}(\boldsymbol{b}, \hat{\boldsymbol{b}})$$

---

## 4. End-to-End Project Workflow

```
[User Image Upload] ──> [File Validation (PNG/JPG/WEBP <= 20MB)]
                              │
                              ▼
                 [Letterbox Resize to 640x640]
                              │
                              ▼
                [RT-DETR-L Forward Pass (best.pt)]
                              │
                              ▼
             [Selectable Post-Processing Stage]
             ├── Pure RT-DETR (Default: Direct query filter at tau)
             ├── Standard Greedy NMS (Diagnostic: IoU >= 0.45)
             └── Soft-NMS (Diagnostic: Gaussian decay sigma=0.5)
                              │
                              ▼
             [Confidence Stratification & Auditing]
             ├── High Confidence (>= 70%) -> Solid Green/Burgundy
             ├── Medium Confidence (40-69%) -> Amber Review Badge
             └── Low Confidence (< 40%) -> Flagged as uncertain
                              │
                              ▼
            [Interactive HTML5 Canvas Visualization & Export]
```

---

## 5. Frontend & Backend Components

### Backend Implementation (`server.py`)
- **Framework**: FastAPI (>=0.115.0) running on Uvicorn (>=0.32.0).
- **Endpoints**:
  - `GET /`: Health check / redirect.
  - `GET /api/health`: JSON health status probe (`{"status": "ok"}`).
  - `GET /api/status`: Returns model health, device name, active checkpoint name, test split benchmark metrics.
  - `GET /api/colab-results`: Exposes the benchmark payload from `kaggle_evaluation_results.json`.
  - `POST /api/predict`: Handles multipart image uploads, executes RT-DETR forward pass, applies selected post-processing, stratifies confidence tiers, and returns JSON detection payloads.
  - `GET /app` & `GET /app/{full_path:path}`: Serves the compiled React production bundle from `frontend/dist/`.

### Frontend Implementation (`frontend/`)
- **Framework**: React 18.3.1 with Vite 6.4.5 bundler, styled with Tailwind CSS 3.4.17 and Lucide React icons.
- **Component Hierarchy**:
  - `App.jsx`: State orchestrator managing upload state, inference execution, parameter toggles, and view modes.
  - `Header.jsx`: Branding header displaying live backend status badge and active checkpoint metadata.
  - `ImageUpload.jsx`: Drag-and-drop zone, file reader, dimension validation, and pre-inference preview canvas.
  - `DetectionSettings.jsx`: Interactive parameter panel with confidence threshold slider (0.05 to 0.95), post-processing method selector (Pure, NMS, Soft-NMS, Raw), IoU threshold slider, and 1-click confidence presets.
  - `DetectionResults.jsx`: Dual-mode viewer (Annotated Canvas vs Side-by-Side comparison), composite high-resolution canvas renderer, pill count summary card, duplicate suppression audit breakdown, and decomposed latency chips.

---

## 6. Verified Implementation Details

Based on direct source code inspection:
1. **Model Loading**: `server.py` loads the model via `ultralytics.RTDETR(CHECKPOINT_PATH)` where `CHECKPOINT_PATH` points to root `best.pt`. Class dictionary is verified as `{0: 'pill'}`.
2. **Duplicate Suppression Audit**: The backend tracks raw transformer predictions ($N_{\text{raw}}$), accepted predictions ($N_{\text{accepted}}$), and suppressed duplicates ($N_{\text{suppressed}} = N_{\text{raw}} - N_{\text{accepted}}$), calculating duplicate reduction percentages.
3. **Execution Guardrails**: Max upload size is enforced at 20 MB; max image dimension is constrained to 4096 px; supported image MIME types are restricted to PNG, JPEG, JPG, and WEBP.
4. **Active Deployment Checkpoint**: Root `best.pt` has an exact file size of **66,212,797 bytes** and SHA-256 hash `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa`.

---

## 7. System Limitations

1. **Hardware Dependent Latency**:
   - On NVIDIA Tesla T4 GPU (Cloud), model inference latency is reported at **47.50 ms** (~21.05 FPS).
   - On host quad-core CPU (Intel Core i5-8350U), model inference latency takes **~1347.4 ms** (~0.74 FPS), resulting in a ~1.5 s roundtrip request time.
2. **Monolayer Assumption**:
   - The visual counting model assumes pills are presented in a planar distribution (tabletop, counting tray, or blister card). Heavily piled pills where lower layers are occluded cannot be detected or counted.
3. **Single Visual Class**:
   - The detector cannot differentiate between active medications and inert placebos, nor can it identify brand names, drug formulations, or dosage strengths.
4. **Specular Reflections**:
   - Empty or crushed blister foil cavities under harsh direct lighting can produce false-positive detections with confidence scores in the 40%–60% range, requiring human review.
