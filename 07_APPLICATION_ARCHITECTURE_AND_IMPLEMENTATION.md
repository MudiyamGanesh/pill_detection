# 07. Application Architecture and Implementation Document

**Project Title:** Pill Detection & Verification System  
**Document Type:** Technical System Architecture, API Contract, Component Design, and Implementation Specification  
**Backend Framework:** FastAPI / Uvicorn (ASGI)  
**Frontend Framework:** React 18, Vite 6, Tailwind CSS, HTML5 Canvas  
**Primary Checkpoint:** `best.pt` (RT-DETR-L, 66,212,797 bytes, SHA-256: `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa`)  
**Deployment Formats:** Local Server (`python server.py`), Containerized Docker, Hugging Face Space (`hf_space_backend/`)

---

## 1. High-Level System Architecture

The Pill Detection system provides an end-to-end web-based pipeline for pharmaceutical pill localization, automated counting, confidence stratification, and benchmark transparency.

```mermaid
flowchart TD
    subgraph Client["Client Browser / User Interface"]
        UI["React 18 Single Page Application"]
        Drop["File Drag & Drop / File Input"]
        Canvas["HTML5 Canvas Overlay Engine"]
        StatView["Confidence Stratification & Metrics Panel"]
    end

    subgraph Backend["FastAPI Application Server (server.py)"]
        Router["ASGI Request Router / CORS Middleware"]
        Validator["Input Sanitizer & Size/Dimension Validator"]
        Cache["Model Cache (Singleton RTDETR Wrapper)"]
        Infer["Inference Engine (device='cpu' / 'cuda')"]
        PostProc["Post-Processing & Bounding Box Normalizer"]
    end

    subgraph Storage["Model & Artifact Storage"]
        Weights[("best.pt (66.2 MB)")]
        KaggleJSON[("kaggle_evaluation_results.json")]
        StaticAssets[("frontend/dist/")]
    end

    Drop -->|HTTP POST multipart/form-data| Router
    Router --> Validator
    Validator -->|PIL RGB Image| Infer
    Weights -.->|Lazy Load on Startup| Cache
    Cache --> Infer
    Infer -->|Bounding Boxes & Confidences| PostProc
    PostProc -->|JSON Structured Payload| Router
    Router -->|JSON Response| UI
    UI --> Canvas
    UI --> StatView

    UI -.->|GET /api/status| Router
    UI -.->|GET /api/colab-results| Router
    Router -.->|Read JSON| KaggleJSON
    Router -.->|Serve Assets| StaticAssets
```

---

## 2. Component Specifications

### 2.1 Backend Server (`server.py`)

- **Runtime Framework:** FastAPI `0.115.0+` running on top of Uvicorn ASGI server.
- **Entrypoint:** `server.py` executed via `python server.py` (default port 8000).
- **Core Responsibilities:**
  1. **Lifecycle & Health:** Exposes zero-dependency readiness and liveness probes (`/`, `/api/health`).
  2. **Metadata & Transparency:** Exposes benchmark provenance and hardware metadata (`/api/status`, `/api/colab-results`).
  3. **Live Inference:** Handles multipart file uploads, validates payload integrity, executes RT-DETR forward passes, stratifies confidence levels, and decomposes latencies (`/api/predict`).
  4. **Static Single Page Application Hosting:** Serves compiled Vite build assets (`frontend/dist`) on `/app` and root fallbacks.

### 2.2 Model Loading & Memory Management

- **Model Class:** `ultralytics.RTDETR`.
- **Target Weights:** `E:\wrkspc\pill_detection\best.pt` (Fallback / alternative: `hf_space_backend/best.pt`).
- **Caching Pattern:** Global dictionary cache (`MODELS`) to prevent reloading weights on consecutive HTTP requests:
  ```python
  def get_model(model_variant: str = "default"):
      global MODELS
      target = BASELINE_CHECKPOINT
      key = str(target)
      if key not in MODELS:
          MODELS[key] = RTDETR(str(target))
      return MODELS[key], target
  ```
- **Device Management:**
  - Hardware detection checks `torch.cuda.is_available()`.
  - In `server.py`, default inference is routed to `device="cpu"` to guarantee fail-safe compatibility across CPU-only host servers (e.g., Railway, standard developer laptops).
  - On Colab or GPU containers, CUDA execution is dynamically supported.

### 2.3 Frontend Dashboard (`frontend/`)

- **Build Toolchain:** Vite 6 (`^6.4.5`) compiling React 18 (`^18.3.1`).
- **Styling:** Tailwind CSS (`^3.4.17`) with PostCSS and Autoprefixer.
- **Icons & Visuals:** `lucide-react` (`^0.475.0`).
- **Visualization:** `recharts` (`^2.15.1`) for confidence distribution charts.
- **Interactive Canvas Engine:**
  - Dynamic overlay canvas renders normalized bounding boxes $[x_1, y_1, x_2, y_2]$ directly over source images.
  - Color-coded boundaries reflect confidence tiers (Green: High $\ge 70\%$, Amber: Medium $40-69\%$, Red / Dashed: Low $< 40\%$).
  - Supports hover inspection and individual box toggling.

---

## 3. REST API Contract & Endpoint Definitions

### 3.1 Endpoint Summary Table

| Method | Endpoint | Purpose | Request Payload | Response Type | Model Loaded? |
| :---: | :--- | :--- | :--- | :--- | :---: |
| `GET` | `/` | Root load-balancer health probe | None | `application/json` | No |
| `GET` | `/api/health` | Lightweight service health probe | None | `application/json` | No |
| `GET` | `/api/status` | Hardware, model metadata, & benchmark summary | None | `application/json` | Yes (Lazy) |
| `GET` | `/api/colab-results` | Verified Kaggle test evaluation metrics | None | `application/json` | No |
| `POST`| `/api/predict` | Live inference, pill counting, and latency profiling | `multipart/form-data` | `application/json` | Yes |
| `GET` | `/app` | Frontend web dashboard application | None | `text/html` | No |

---

### 3.2 Endpoint Detailed Specifications

#### `GET /api/health`
- **Description:** Rapid heartbeat check for orchestration layers (Docker, Kubernetes, Railway).
- **Response Schema:**
  ```json
  {
    "status": "healthy",
    "service": "rt_detr_pill_detection",
    "model_loaded": true,
    "checkpoint_exists": true,
    "active_checkpoint": "best.pt"
  }
  ```

#### `GET /api/status`
- **Description:** Exposes complete system diagnostic state, model weight attributes, accelerator status, and Kaggle test benchmark summaries.
- **Key Response Fields:**
  - `status`: `"online"`
  - `pipeline`: `"Pure End-to-End RT-DETR (Native Set Prediction)"`
  - `model_architecture`: `"RT-DETR-L (Real-Time Detection Transformer)"`
  - `active_checkpoint`: Absolute path to `best.pt`
  - `checkpoint_size_mb`: `63.15`
  - `device`: `"CUDA"` or `"CPU (Host: ...)"`
  - `test_split_metrics`: Object containing `mAP50: 0.9892`, `mAP50-95: 0.9510`, `precision: 0.9682`, `recall: 0.9629`.

#### `GET /api/colab-results`
- **Description:** Returns the complete JSON payload of [kaggle_evaluation_results.json](file:///E:/wrkspc/pill_detection/kaggle_evaluation_results.json).
- **Status Codes:**
  - `200 OK`: File exists and successfully parsed.
  - `404 Not Found`: Metrics record missing.
  - `500 Internal Server Error`: JSON corruption.

#### `POST /api/predict`
- **Description:** Primary inference endpoint. Accepts an image file, runs RT-DETR set prediction, normalizes coordinates, stratifies confidence scores, and returns bounding boxes.
- **Request Parameters:**
  - `file`: `UploadFile` (Required) — Binary image stream (PNG, JPEG, WEBP). Max size: 20 MiB. Max dimensions: $4096 \times 4096\text{ px}$.
  - `conf`: `float` (Optional Query / Form param) — Detection confidence threshold $\in [0.01, 0.99]$. Defaults to validation-calibrated optimal threshold $\tau = 0.50$.
- **Validation Rules:**
  - Enforces `len(contents) <= 20 * 1024 * 1024` ($20\text{ MB}$). Returns `413 Request Entity Too Large` on violation.
  - Verifies image decoding using PIL. Verifies width and height $\le 4096\text{ px}$. Returns `400 Bad Request` on corrupt or oversized imagery.
- **Execution Pipeline:**
  1. `t_start`: Records request entry timestamp.
  2. **Preprocessing:** PIL decoding, RGB conversion, dimension check ($\sim 3 - 5\text{ ms}$).
  3. **Inference:** `model.predict(pil_img, conf=effective_conf, device="cpu", verbose=False)` ($\sim 1200 - 1400\text{ ms}$ on CPU; $\sim 38 - 48\text{ ms}$ on CUDA).
  4. **Post-Processing:** Iterates predicted boxes, computes normalized coordinates $[x_1/w, y_1/h, x_2/w, y_2/h]$, classifies into confidence tiers (High $\ge 0.70$, Medium $0.40 - 0.69$, Low $< 0.40$), and flags review alerts if low-confidence detections exist ($\sim 2 - 5\text{ ms}$).
- **Response Schema:**
  ```json
  {
    "success": true,
    "is_live_inference": true,
    "pipeline": "Pure End-to-End RT-DETR (Native Set Prediction)",
    "checkpoint_used": "E:\\wrkspc\\pill_detection\\best.pt",
    "filename": "sample_blister.jpg",
    "width": 640,
    "height": 640,
    "image_resolution": "640 × 640 px",
    "device": "CPU (Host: Intel Core i5-8350U)",
    "preprocess_latency_ms": 4.12,
    "model_inference_latency_ms": 1324.50,
    "post_processing_latency_ms": 2.18,
    "total_request_latency_ms": 1330.80,
    "latency_breakdown": {
      "preprocess_ms": 4.12,
      "inference_ms": 1324.50,
      "postprocess_ms": 2.18,
      "total_ms": 1330.80
    },
    "confidence_threshold": 0.50,
    "is_pure_rtdetr": true,
    "predicted_count": 10,
    "detections": [
      {
        "id": "pred_0",
        "rank": 1,
        "class_id": 0,
        "class_name": "pill",
        "confidence": 0.9421,
        "tier": "high",
        "tier_label": "High Confidence (≥70%)",
        "needs_review": false,
        "box_xyxy": [124.5, 88.2, 185.0, 149.6],
        "box_normalized": [0.1945, 0.1378, 0.2891, 0.2338]
      }
    ],
    "confidence_summary": {
      "high": 9,
      "medium": 1,
      "low": 0,
      "review_required": false,
      "quality_status": "optimal",
      "quality_label": "All detections have high/medium confidence"
    }
  }
  ```

---

## 4. Software Dependencies and Environment Requirements

### 4.1 Python Backend Dependencies (`requirements.txt`)

```text
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
python-multipart>=0.0.12
pydantic>=2.9.0
pillow>=10.4.0
numpy>=1.26.4
torch>=2.2.0
torchvision>=0.17.0
ultralytics>=8.3.0
kagglehub>=0.3.0
```

### 4.2 Node.js Frontend Dependencies (`frontend/package.json`)

- `react`: `^18.3.1`
- `react-dom`: `^18.3.1`
- `vite`: `^6.4.5`
- `tailwindcss`: `^3.4.17`
- `lucide-react`: `^0.475.0`
- `recharts`: `^2.15.1`
- `clsx`: `^2.1.1`
- `tailwind-merge`: `^3.0.1`

---

## 5. Deployment Configurations

### 5.1 Local Standalone Deployment
```bash
# 1. Build Frontend
cd frontend
npm install
npm run build
cd ..

# 2. Launch Backend & Dashboard
python server.py
# Server binds to http://0.0.0.0:8000
```

### 5.2 Containerized Docker Deployment (`Dockerfile`)
- Base image: `python:3.10-slim`.
- Installs `ffmpeg`, `libsm6`, `libxext6` system libraries required by OpenCV and PIL.
- Copies `best.pt`, `kaggle_evaluation_results.json`, `server.py`, and pre-compiled `frontend/dist/`.
- Executes via `uvicorn server.py:app --host 0.0.0.0 --port $PORT`.

### 5.3 Hugging Face Space (`hf_space_backend/`)
- Contains standalone `app.py`, `Dockerfile`, and isolated `best.pt` copy.
- Provides public REST inference endpoints and Gradio/FastAPI compatible routing.

---

## 6. Runtime Latency and Operational Boundaries

1. **Hardware Disparity:**
   - **Colab GPU (Tesla T4):** $\sim 47.50\text{ ms}$ pure inference latency ($21.05\text{ FPS}$).
   - **Host CPU (Intel Core i5-8350U):** $\sim 1324\text{ ms}$ inference latency ($\sim 0.75\text{ FPS}$).
   - Applications requiring real-time camera video streaming ($>15\text{ FPS}$) require dedicated GPU hardware.
2. **Memory Footprint:**
   - Model weights on disk: $63.15\text{ MiB}$ ($66,212,797\text{ bytes}$).
   - Resident Memory (Process RSS): $\sim 722\text{ MiB}$ on CPU host.
   - GPU VRAM footprint: $\sim 1.45\text{ GiB}$ when allocated on CUDA device.
3. **Safety & Classification Boundary:**
   - The application strictly detects bounding box locations for `class 0: pill`.
   - It does not extract pill imprints, identify active pharmaceutical ingredients (APIs), assess chemical degradation, or verify prescription matching.
