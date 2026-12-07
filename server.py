"""
RT-DETR Visual Evaluation & Inference Backend Server
Serves the complete React production dashboard and provides REST API endpoints
for model health, post-processing duplicate audits, and live neutral benchmark inference.

Run with: python server.py
Access at: http://localhost:8000
"""

import os
import io
import time
import math
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
from PIL import Image
import numpy as np

# Resolve base project directory relative to this script
BASE_DIR = Path(__file__).resolve().parent

# Checkpoint paths - Fine-tuned RT-DETR-L on Kaggle Pills Dataset (10,559 images, 140,000+ pills)
BASELINE_CHECKPOINT = BASE_DIR / "best.pt"
KAGGLE_METRICS_FILE = BASE_DIR / "kaggle_evaluation_results.json"
CHECKPOINT_PATH = BASELINE_CHECKPOINT

PLOTS_DIR = BASE_DIR / "plots"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

# Input constraints
MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_DIMENSION = 4096          # 4096 px width / height
ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "JPG", "WEBP"}

# Load Ultralytics RT-DETR if available
MODEL_AVAILABLE = False
try:
    import torch
    from ultralytics import RTDETR
    MODEL_AVAILABLE = True
except ImportError as e:
    print(f"Warning: ultralytics or torch import failed: {e}. Live inference will be disabled.")

app = FastAPI(
    title="RT-DETR Visual Evaluation Dashboard & API",
    description="Backend service and web host for RT-DETR model predictions, counting analysis, and post-processing audit.",
    version="1.0.0"
)

# CORS: wildcard origins require credentials=False (browsers reject * + credentials)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=r"https://.*\.(vercel\.app|railway\.app|up\.railway\.app)",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model cache
MODELS = {}

def get_model(model_variant: str = "default"):
    global MODELS
    if not MODEL_AVAILABLE:
        return None, None
    target = BASELINE_CHECKPOINT
    if not target.exists():
        print(f"Error: Model checkpoint not found at {target}")
        return None, None

    key = str(target)
    if key not in MODELS:
        print(f"Loading RT-DETR model weights from {target}...")
        try:
            MODELS[key] = RTDETR(str(target))
            print(f"Model loaded successfully from {target.name}.")
        except Exception as ex:
            print(f"Error loading model weights: {ex}")
            return None, None
    return MODELS[key], target

# Mount static plots if directory exists
if PLOTS_DIR.exists():
    app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")


@app.get("/")
def root() -> Dict[str, Any]:
    """Railway / load-balancer friendly root probe (does not load model weights)."""
    return {
        "service": "rt_detr_pill_detection",
        "status": "ok",
        "docs": "/docs",
        "endpoints": ["/api/health", "/api/status", "/api/predict"],
    }


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Lightweight health check that returns immediately without loading model weights."""
    return {
        "status": "healthy",
        "service": "rt_detr_pill_detection",
        "model_loaded": len(MODELS) > 0,
        "checkpoint_exists": CHECKPOINT_PATH.exists(),
        "active_checkpoint": str(CHECKPOINT_PATH.name)
    }

@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    """Returns model health, hardware environment, benchmark metrics, and artifact availability."""
    has_cuda = False
    if MODEL_AVAILABLE:
        try:
            has_cuda = torch.cuda.is_available()
        except Exception:
            pass
    
    model, target_path = get_model()

    benchmark_metrics = None
    gpu_benchmark = None
    counting_audit = None
    if KAGGLE_METRICS_FILE.exists():
        try:
            with open(KAGGLE_METRICS_FILE, "r", encoding="utf-8") as f:
                b_data = json.load(f)
                benchmark_metrics = b_data.get("test_evaluation_metrics")
                gpu_benchmark = b_data.get("latency_benchmark")
                counting_audit = b_data.get("counting_audit")
        except Exception:
            pass
    
    return {
        "status": "online",
        "pipeline": "Pure End-to-End RT-DETR (Native Set Prediction)",
        "model_architecture": "RT-DETR-L (Real-Time Detection Transformer)",
        "active_checkpoint": str(target_path) if target_path else str(CHECKPOINT_PATH),
        "active_checkpoint_name": "RT-DETR-L (Fine-Tuned on Kaggle Pills Dataset)",
        "dataset_source": "alexanderyyy/pills-detection-dataset (10,559 images, 140,000+ pills)",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_exists": CHECKPOINT_PATH.exists(),
        "checkpoint_size_mb": round(os.path.getsize(str(CHECKPOINT_PATH)) / (1024**2), 2) if CHECKPOINT_PATH.exists() else 0,
        "model_loaded": model is not None,
        "device": "CUDA" if has_cuda else "CPU",
        "cuda_available": has_cuda,
        "classes": {0: "pill"},
        "test_split_metrics": benchmark_metrics,
        "gpu_latency_benchmark": gpu_benchmark,
        "counting_audit": counting_audit
    }

@app.get("/api/colab-results")
def get_colab_results() -> Dict[str, Any]:
    """Returns the verified independent test split evaluation benchmark metrics."""
    if KAGGLE_METRICS_FILE.exists():
        try:
            with open(KAGGLE_METRICS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    raise HTTPException(status_code=404, detail="Kaggle evaluation results not found.")

@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...),
    conf: Optional[float] = Query(None),
    model_name: Optional[str] = Query(None),
    confidence_threshold: Optional[float] = Form(None),
    model_variant: Optional[str] = Form(None)
):
    """
    Runs Pure End-to-End RT-DETR inference on an uploaded image.
    Leverages native Transformer set prediction without heuristic Non-Maximum Suppression (NMS).
    Decomposes latencies into pre-processing, forward pass inference, and post-processing.
    Provides confidence stratification (High >= 70%, Medium 40-69%, Low < 40%) and review alerts.
    """
    t_start = time.perf_counter()

    # Parameter normalization & validation (Calibrated default: 0.50)
    effective_conf = conf if conf is not None else (confidence_threshold if confidence_threshold is not None else 0.50)
    selected_variant = model_name or model_variant or "default"
    effective_conf = max(0.01, min(0.99, float(effective_conf)))

    model, target_path = get_model(selected_variant)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RT-DETR model is not initialized or checkpoint is unavailable."
        )

    # 1. Enforce file size limit & read image
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size ({len(contents)/(1024**2):.1f} MB) exceeds maximum allowed size of 20MB."
        )

    # 2. Validate image format & dimensions (Preprocessing)
    try:
        pil_img = Image.open(io.BytesIO(contents))
        img_format = (pil_img.format or "").upper()
        if img_format not in ALLOWED_IMAGE_FORMATS and not file.filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported image format '{img_format}'. Supported formats: PNG, JPG, JPEG, WEBP."
            )
        pil_img = pil_img.convert("RGB")
        w, h = pil_img.size
        print(f"[PREDICT DEBUG] Received filename='{file.filename}', PIL size=({w}, {h})")
        try:
            with open(BASE_DIR / "last_user_upload.jpg", "wb") as f_out:
                f_out.write(contents)
        except Exception as e_save:
            print(f"[PREDICT DEBUG] Could not save last_user_upload.jpg: {e_save}")
        if w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Image dimensions ({w}x{h}) exceed maximum allowed dimension of {MAX_IMAGE_DIMENSION}px."
            )
    except HTTPException:
        raise
    except Exception as img_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted image file: {str(img_err)}"
        )

    t_pre_end = time.perf_counter()
    preprocess_latency_ms = round((t_pre_end - t_start) * 1000.0, 2)

    # 3. Model Inference timing (Pure neural forward pass)
    t_infer_start = time.perf_counter()
    try:
        results = model.predict(
            pil_img,
            conf=effective_conf,
            device="cpu",
            verbose=False
        )
    except Exception as infer_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed: {str(infer_err)}"
        )
    t_infer_end = time.perf_counter()
    infer_latency_ms = round((t_infer_end - t_infer_start) * 1000.0, 2)

    # 4. Post-Processing & Confidence Stratification timing (Pure RT-DETR Set Prediction)
    t_post_start = time.perf_counter()
    accepted_predictions = []

    if results and len(results) > 0:
        res = results[0]
        boxes = res.boxes
        for i, b in enumerate(boxes):
            xyxy = b.xyxy[0].tolist()
            conf_val = float(b.conf[0])
            cls_id = int(b.cls[0])
            
            x1, y1, x2, y2 = xyxy
            x1_norm = max(0.0, min(1.0, x1 / float(w)))
            y1_norm = max(0.0, min(1.0, y1 / float(h)))
            x2_norm = max(0.0, min(1.0, x2 / float(w)))
            y2_norm = max(0.0, min(1.0, y2 / float(h)))

            # Multi-tier confidence classification
            if conf_val >= 0.70:
                tier = "high"
                tier_label = "High Confidence (≥70%)"
                needs_review = False
            elif conf_val >= 0.40:
                tier = "medium"
                tier_label = "Medium Confidence (40–69%)"
                needs_review = False
            else:
                tier = "low"
                tier_label = "Low / Borderline (<40%)"
                needs_review = True

            box_dict = {
                "id": f"pred_{i}",
                "rank": i + 1,
                "raw_index": i,
                "class_id": cls_id,
                "class_name": "pill" if cls_id == 0 else f"class_{cls_id}",
                "confidence": round(conf_val, 4),
                "tier": tier,
                "tier_label": tier_label,
                "needs_review": needs_review,
                "box_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "box_normalized": [round(x1_norm, 4), round(y1_norm, 4), round(x2_norm, 4), round(y2_norm, 4)]
            }
            accepted_predictions.append(box_dict)

    # Compute Stratification Metrics
    high_conf_count = sum(1 for p in accepted_predictions if p["tier"] == "high")
    med_conf_count = sum(1 for p in accepted_predictions if p["tier"] == "medium")
    low_conf_count = sum(1 for p in accepted_predictions if p["tier"] == "low")
    review_required = low_conf_count > 0
    quality_status = "review_recommended" if review_required else "optimal"
    quality_label = (
        f"{low_conf_count} detection(s) have borderline confidence (<40%) — manual review recommended"
        if review_required
        else "All detections have high/medium confidence"
    )

    t_post_end = time.perf_counter()
    post_latency_ms = round((t_post_end - t_post_start) * 1000.0, 2)
    total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    has_cuda = False
    if MODEL_AVAILABLE:
        try:
            has_cuda = torch.cuda.is_available()
        except Exception:
            pass
    device_label = "CUDA (GPU)" if has_cuda else "CPU (Host: Intel Core i5-8350U)"

    return {
        "success": True,
        "is_live_inference": True,
        "pipeline": "Pure End-to-End RT-DETR (Native Set Prediction)",
        "checkpoint_used": str(target_path.resolve()) if target_path else str(CHECKPOINT_PATH),
        "model_variant": "20-Epoch Fine-Tuned (Colab GPU)" if target_path and "colab" in str(target_path) else "1-Epoch Baseline",
        "filename": file.filename,
        "width": w,
        "height": h,
        "image_resolution": f"{w} × {h} px",
        "device": device_label,
        # Decomposed Latency Breakdown
        "preprocess_latency_ms": preprocess_latency_ms,
        "model_inference_latency_ms": infer_latency_ms,
        "post_processing_latency_ms": post_latency_ms,
        "total_request_latency_ms": total_latency_ms,
        "latency_breakdown": {
            "preprocess_ms": preprocess_latency_ms,
            "inference_ms": infer_latency_ms,
            "postprocess_ms": post_latency_ms,
            "total_ms": total_latency_ms
        },
        "confidence_threshold": effective_conf,
        "is_pure_rtdetr": True,
        # Counts and Predictions
        "predicted_count": len(accepted_predictions),
        "predictions": accepted_predictions,
        "detections": accepted_predictions,
        # Confidence Stratification
        "confidence_summary": {
            "high": high_conf_count,
            "medium": med_conf_count,
            "low": low_conf_count,
            "review_required": review_required,
            "quality_status": quality_status,
            "quality_label": quality_label
        },
        "explanation": "Native Transformer set prediction queries retained directly without heuristic Non-Maximum Suppression.",
        "summary": {
            "total_detections": len(accepted_predictions),
            "high_confidence_count": high_conf_count,
            "medium_confidence_count": med_conf_count,
            "low_confidence_count": low_conf_count,
            "review_required": review_required,
            "confidence_threshold": effective_conf,
            "counts_by_class": {"pill": len(accepted_predictions)}
        }
    }

# Optional: mount frontend dist when present (local all-in-one mode).
# On Railway API-only deploys, FRONTEND_DIST is omitted via .dockerignore.
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/app")
    async def serve_index():
        return FileResponse(
            str(FRONTEND_DIST / "index.html"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
        )

    @app.get("/app/{full_path:path}")
    async def catch_all(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Endpoint not found")
        file_path = FRONTEND_DIST / full_path
        if file_path.exists() and file_path.is_file():
            return FileResponse(str(file_path))
        return FileResponse(
            str(FRONTEND_DIST / "index.html"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
        )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print("=" * 70)
    print("🚀 Starting RT-DETR Visual Evaluation & Inference Dashboard")
    print(f"👉 Web Dashboard Link: http://localhost:{port}")
    print(f"👉 API Documentation: http://localhost:{port}/docs")
    print(f"👉 Model Checkpoint:  {CHECKPOINT_PATH} (exists: {CHECKPOINT_PATH.exists()})")
    print("=" * 70)
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
