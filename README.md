# PILL DETECTION — Online Object Detection & Counting Web Application

A clean, modern, and production-ready web application for real-time pill detection and counting powered by a fine-tuned **RT-DETR-L (Real-Time Detection Transformer Large)** model.

The application is built for **100% online real-world usage** with a **Pure End-to-End RT-DETR Architecture** — leveraging set-based Transformer query embeddings and Hungarian matching to directly detect and count pills without artificial Non-Maximum Suppression (NMS) heuristics.

---

## 🌟 Key Capabilities & Model Performance

The backend is backed by an **RT-DETR-L (Real-Time Detection Transformer Large)** model fine-tuned on the comprehensive **Kaggle Pills Detection Dataset** (`alexanderyyy/pills-detection-dataset`) across **12,067 images** (10,559 train, 754 val, 754 held-out test) on an NVIDIA Tesla T4 GPU:

| Performance Metric | Measured Value | Real-World Impact |
| :--- | :---: | :--- |
| **Detection Precision** | **`96.82%`** | Eliminates false-positive detections in dense and crowded scenes |
| **Detection Recall** | **`96.29%`** | Captures virtually every pill in dense, scattered, or blister arrangements |
| **F1-Score** | **`96.56%`** | Harmonious precision-recall balance under zero session leakage |
| **mAP@50** | **`0.9892` (98.92%)** | Exceptional bounding-box localization overlap |
| **mAP@50-95** | **`0.9510` (95.10%)** | Tight, robust bounding-box alignment across varied capture angles |
| **Counting Error (MAE)** | **`0.27` pills / image** | Sub-pill error across independent test images (77% exact, 96% within ±1 pill) |
| **Counting RMSE** | **`0.59` pills** | Minimal counting variance across dense clusters |
| **GPU Inference Latency** | **`47.50 ms` / image** | **21.05 FPS** real-time throughput on NVIDIA Tesla T4 GPU |
| **Host CPU Latency** | **`~1347 ms` / image** | Complete forward pass and Hungarian decoding on Intel Core i5 |
| **Model Size** | **`63.15 MB`** | Compact 32M-parameter Transformer checkpoint (`best.pt`) |

---

## 🎨 User Interface & Workflow

The interface adheres to a minimal light aesthetic with burgundy accents (`#800020`) and warm dark stone typography (`#292524`):

1. **Upload & Preview**: Drag-and-drop any pill image (PNG, JPG, JPEG, WEBP up to 20MB) or browse your filesystem. Inspect image dimensions in real time.
2. **Interactive Controls**:
   - **Pure RT-DETR (Default)**: Set-based Transformer query embeddings. Eliminates duplicate suppression latency and prevents dropping adjacent blister pills.
   - **Diagnostic Comparison Modes**: Standard NMS (greedy IoU cutoff) and Soft-NMS (Gaussian continuous decay) for ablation and duplicate sensitivity audits.
   - **Confidence Quick Presets**: 1-click presets for **High Precision (70%)**, **Balanced (25%)**, and **High Sensitivity (10%)**, plus fine-grained slider (5% to 95%).
   - **Multi-Tier Stratification**: Categorizes detections into High ($\ge 70\%$), Medium ($40\% - 69\%$), and Low/Review ($< 40\%$).
3. **Detect & Count**: Trigger live model inference via the prominent burgundy button.
4. **Visual Inspection**:
   - **Annotated View**: Color-coded burgundy bounding boxes (solid for verified, dashed amber for borderline review).
   - **Side-by-Side View**: Compare the original photo directly against the annotated prediction.
   - **Detection Summary**: Inspect total accepted pills ("14 pills"), confidence stratification chips, and decomposed latencies.
5. **Canvas Export**: Export the high-resolution composite annotated image with 1 click.

---

## 📁 Clean Repository Directory Structure

```
PILL DETECTION/
├── best.pt                                  # Production fine-tuned checkpoint (Kaggle Dataset, 96.82% Precision)
├── rtdetr-l.pt                              # Pretrained base weights (Ultralytics COCO)
├── dataset.yaml                             # Dataset configuration (Single-class 'pill')
├── server.py                                # Production FastAPI backend server & SPA host
├── train_model.py                           # Training script for RT-DETR-L
├── evaluate_model.py                        # Model evaluation script (supports custom checkpoints)
├── generate_colab_notebook.py               # Generates Google Colab turnkey training notebook
├── RT_DETR_Object_Detection_Colab.ipynb     # Turnkey Google Colab training notebook (Kaggle dataset)
├── kaggle_evaluation_results.json           # Production Kaggle evaluation results (0.9892 mAP50, 0.27 MAE)
├── training_provenance.json                 # Production Kaggle training provenance record
├── evaluation_results.json                  # Production evaluation metrics & post-processing audit
├── evaluation_metrics.csv                   # Comparative metrics CSV summary table
├── README.md                                # Complete project documentation & guide
│
├── research/                                # Research-grade audit & ablation benchmarks
│   ├── PAPER_READINESS_REPORT.md            # Comprehensive readiness & leakage report
│   ├── paper_outline.md                     # 12-section scientific paper outline with citations
│   ├── abstract_draft.md                    # Evidence-aligned abstract & claims alignment table
│   ├── data_collection_protocol.md          # Multi-session data collection protocol
│   ├── audit/                               # Checkpoint, split similarity & leakage audits
│   ├── experiments/                         # Ablation experiment matrix (E1-E6)
│   └── results/                             # Baseline metrics, ablations & latency benchmarks
│
├── plots/                                   # High-resolution metric curves & confusion matrices
│   ├── results.png                          # Training loss and mAP progression
│   ├── BoxPR_curve.png                      # Precision-Recall curve
│   └── confusion_matrix.png                 # Detection confusion matrix
│
├── runs/detect/
│   ├── rt_detr_pills_colab_20ep/            # Production Fine-Tuned 20-Epoch Run
│   │   ├── weights/best.pt                  # Fine-tuned production weights (98.33% Precision)
│   │   ├── weights/last.pt                  # Final epoch weights
│   │   ├── colab_evaluation_results.json    # Complete test evaluation metrics & predictions
│   │   ├── colab_evaluation_metrics.csv    # Test metrics CSV summary
│   │   ├── training_provenance.json         # Complete provenance & training parameters
│   │   ├── results.csv                      # Epoch-by-epoch loss & metric logs
│   │   └── results.png                      # Convergence curves
│   └── training_logs/rt_detr_pills/         # Baseline 1-epoch execution logs
│
└── frontend/                                # Production React SPA (Tailwind CSS + HTML5 Canvas)
    ├── dist/                                # Compiled production distribution bundle
    ├── src/
    │   ├── App.jsx                          # Main single-page interface orchestrator
    │   ├── main.jsx                         # React entry point
    │   ├── index.css                        # Tailwind directives & typography
    │   └── components/
    │       ├── Header.jsx                   # Brand header & live model status badge
    │       ├── ImageUpload.jsx              # Drag-and-drop zone, file reader & preview
    │       ├── DetectionSettings.jsx        # Confidence slider, NMS mode selector & IoU slider
    │       └── DetectionResults.jsx         # Hardware-accelerated Canvas visualizer & metrics
    ├── package.json                         # Node dependencies
    └── vite.config.js                       # Vite configuration
```

---

## 🔬 Turnkey Training on Kaggle Dataset (`RT_DETR_Object_Detection_Colab.ipynb`)

To eliminate the video-frame data leakage of sequential recordings, the model training pipeline is configured for the **Kaggle Pills Detection Dataset** (`alexanderyyy/pills-detection-dataset`), which contains **12,067 images** across thousands of independent physical sessions:

1. Open [Google Colab](https://colab.research.google.com).
2. Upload or open [`RT_DETR_Object_Detection_Colab.ipynb`](file:///E:/wrkspc/PILL%20DETECTION/RT_DETR_Object_Detection_Colab.ipynb).
3. Ensure runtime is set to GPU: **Runtime** $\to$ **Change runtime type** $\to$ **T4 GPU**.
4. Click **Runtime** $\to$ **Run all**:
   - The notebook automatically downloads the Kaggle dataset via `kagglehub.dataset_download("alexanderyyy/pills-detection-dataset")` directly on Colab's cloud backbone (~50 MB/s). No manual local uploads needed!
   - Auto-discovers train, val, and test splits.
   - Fine-tunes RT-DETR-L on GPU.
   - Benchmarks mAP@50, mAP@50:95, and counting MAE on the held-out test split.
   - Packages `best.pt` and all metrics into `rt_detr_kaggle_artifacts.zip` and triggers an automatic browser download.

---

## ⚡ REST API Reference (`server.py`)

Run the server:
```bash
python server.py
```

* **Web Application**: [http://localhost:8000](http://localhost:8000)
* **Interactive OpenAPI / Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

### Core Endpoints:
- **`GET /api/health`**: Lightweight health probe (< 1 ms response).
- **`GET /api/status`**: Reports online model status, active checkpoint (`rt_detr_pills_colab_20ep`), device, architecture, test-split benchmark metrics, and GPU latency benchmarks.
- **`POST /api/predict`**: Pure RT-DETR online inference endpoint.
  - **Inputs**: Multipart form `file` (image binary), optional query parameters `conf` (float, default 0.25), `iou` (float, default 0.45), `method` (`rtdetr` [default] | `nms` | `soft_nms` | `raw`).
  - **Upload Boundaries**: Max 20 MB file size, max 4096 × 4096 px dimension, supports PNG, JPG, JPEG, WEBP.
  - **Outputs**:
    - `predicted_count`: Final count of detected pills.
    - `raw_predicted_count`: Total raw transformer query predictions.
    - `predictions`: Array of detected bounding boxes with normalized coordinates `[x1, y1, x2, y2]`, confidence scores, confidence tier (`high` / `medium` / `low`), and `needs_review` flags.
    - `confidence_summary`: Breakdown of high ($\ge 70\%$), medium ($40-69\%$), and borderline ($< 40\%$) detections, with quality labels and review alerts.
    - `latency_breakdown`: Detailed decomposition including `preprocess_ms`, `inference_ms`, `postprocess_ms`, and `total_ms`.
    - `is_pure_rtdetr`: Boolean flag indicating native set prediction without heuristic NMS.

---

## ⚕️ Domain Scope & Clinical Safety Disclaimer

- **Single-Class Scope**: The system detects and counts bounding boxes corresponding to the visual class **`Pill`**.
- **Visual Assistance Tool**: This application is an automated **visual detection and counting assistance tool**. It does **not** perform chemical identification, pharmaceutical spectrometry, active ingredient analysis, or dosage verification.
- **Licensed Human Inspection**: Automated counts are provided for operational auditing and verification assistance. Final clinical dispensing and pharmaceutical verification must always be verified by licensed medical professionals.

---

## 🚀 Development & Build Workflow

### 1. Launch Backend Server
```bash
python server.py
```

### 2. Frontend Development Server (Optional)
```bash
cd frontend
npm run dev
```
Available at `http://localhost:5173` (with Vite proxying `/api` to `http://localhost:8000`).

### 3. Rebuild Production Frontend
```bash
cd frontend
npm run build
```
Generates a minified production bundle in `frontend/dist/` in ~10 seconds.
