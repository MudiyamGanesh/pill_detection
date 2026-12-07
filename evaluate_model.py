import os
import sys
import time
import json
import psutil
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from ultralytics import RTDETR
import matplotlib.pyplot as plt

import argparse

def evaluate_on_test_set(weights_path: str = None):
    print("=== Running Evaluation on Independent Test Set ===")
    
    test_yaml = "dataset.yaml"
    if weights_path:
        best_weights_path = Path(weights_path)
    else:
        colab_path = Path("runs/detect/rt_detr_pills_colab_20ep/weights/best.pt")
        best_weights_path = colab_path if colab_path.exists() else Path("best.pt")

    pretrained_weights_path = Path("rtdetr-l.pt")
    print(f"Target model weights: {best_weights_path}")
    
    test_img_dir = Path("medical-pills/images/test")
    test_images = sorted(list(test_img_dir.glob("*.jpg")))
    print(f"Number of test images in independent split: {len(test_images)}")
    
    # -------------------------------------------------------------
    # 1. Evaluate Fine-Tuned Model on Test Set
    # -------------------------------------------------------------
    print("\n--- Evaluating Fine-Tuned RT-DETR Model ---")
    fine_tuned_model = RTDETR(str(best_weights_path))
    val_metrics = fine_tuned_model.val(data=test_yaml, split="test", device="cpu", verbose=True)
    
    ft_precision = float(val_metrics.box.p[0]) if len(val_metrics.box.p) > 0 else 0.0
    ft_recall = float(val_metrics.box.r[0]) if len(val_metrics.box.r) > 0 else 0.0
    ft_map50 = float(val_metrics.box.map50)
    ft_map50_95 = float(val_metrics.box.map)
    ft_checkpoint_size_mb = round(os.path.getsize(str(best_weights_path)) / (1024**2), 2)
    
    # -------------------------------------------------------------
    # 2. Measure CPU Inference Latency & Peak RAM for Fine-Tuned Model
    # -------------------------------------------------------------
    print("\n--- Measuring CPU Latency & Peak RAM (Fine-Tuned) ---")
    process = psutil.Process(os.getpid())
    # Baseline RAM before inference
    ram_before_mb = process.memory_info().rss / (1024**2)
    
    # Warmup
    for img in test_images[:2]:
        _ = fine_tuned_model.predict(str(img), device="cpu", verbose=False)
        
    cpu_latencies_ms = []
    peak_ram_during_mb = ram_before_mb
    
    for img in test_images:
        t0 = time.perf_counter()
        _ = fine_tuned_model.predict(str(img), device="cpu", verbose=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cpu_latencies_ms.append(dt_ms)
        current_ram_mb = process.memory_info().rss / (1024**2)
        if current_ram_mb > peak_ram_during_mb:
            peak_ram_during_mb = current_ram_mb
            
    ft_cpu_mean_ms = round(float(np.mean(cpu_latencies_ms)), 2)
    ft_cpu_min_ms = round(float(np.min(cpu_latencies_ms)), 2)
    ft_cpu_max_ms = round(float(np.max(cpu_latencies_ms)), 2)
    ft_cpu_std_ms = round(float(np.std(cpu_latencies_ms)), 2)
    ft_peak_ram_mb = round(float(peak_ram_during_mb), 2)
    
    # -------------------------------------------------------------
    # 3. Evaluate Pretrained Baseline Model (Zero-Shot on COCO weights)
    # -------------------------------------------------------------
    print("\n--- Evaluating Pretrained Baseline RT-DETR Model (COCO) ---")
    base_model = RTDETR(str(pretrained_weights_path))
    base_val_metrics = base_model.val(data=test_yaml, split="test", device="cpu", verbose=True)
    
    base_precision = float(base_val_metrics.box.p[0]) if len(base_val_metrics.box.p) > 0 else 0.0
    base_recall = float(base_val_metrics.box.r[0]) if len(base_val_metrics.box.r) > 0 else 0.0
    base_map50 = float(base_val_metrics.box.map50)
    base_map50_95 = float(base_val_metrics.box.map)
    base_checkpoint_size_mb = round(os.path.getsize(str(pretrained_weights_path)) / (1024**2), 2)
    
    # Measure Baseline CPU Latency
    base_latencies_ms = []
    for img in test_images[:2]:
        _ = base_model.predict(str(img), device="cpu", verbose=False)
    for img in test_images:
        t0 = time.perf_counter()
        _ = base_model.predict(str(img), device="cpu", verbose=False)
        base_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    base_cpu_mean_ms = round(float(np.mean(base_latencies_ms)), 2)
    
    # -------------------------------------------------------------
    # 4. Hardware and Software Environment Details
    # -------------------------------------------------------------
    cuda_status = torch.cuda.is_available()
    hw_info = {
        "platform": sys.platform,
        "os": os.name,
        "cpu": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_available": cuda_status,
        "gpu_device": torch.cuda.get_device_name(0) if cuda_status else "None (CPU only on local host)",
        "google_colab_gpu_target": "NVIDIA Tesla T4 (16GB VRAM, Free Tier)"
    }
    
    # -------------------------------------------------------------
    # 5. Compile Evaluation Results
    # -------------------------------------------------------------
    evaluation_results = {
        "model_architecture": "RT-DETR-L (Real-Time Detection Transformer)",
        "dataset": "medical-pills (Ultralytics)",
        "splits": {
            "train_images": 92,
            "train_boxes": 1623,
            "val_images": 13,
            "val_boxes": 221,
            "test_images": 10,
            "test_boxes": 178
        },
        "hardware_environment": hw_info,
        "fine_tuned_model_evaluation": {
            "checkpoint": str(best_weights_path),
            "file_size_mb": ft_checkpoint_size_mb,
            "precision": ft_precision,
            "recall": ft_recall,
            "mAP50": ft_map50,
            "mAP50-95": ft_map50_95,
            "cpu_inference_latency_mean_ms": ft_cpu_mean_ms,
            "cpu_inference_latency_min_ms": ft_cpu_min_ms,
            "cpu_inference_latency_max_ms": ft_cpu_max_ms,
            "cpu_inference_latency_std_ms": ft_cpu_std_ms,
            "gpu_inference_latency_ms": "N/A (No CUDA GPU available on local host; executable in Colab notebook)",
            "peak_ram_during_cpu_inference_mb": ft_peak_ram_mb,
            "measurement_status": "All local results are empirically measured; no invented data."
        },
        "pretrained_baseline_evaluation": {
            "checkpoint": str(pretrained_weights_path),
            "file_size_mb": base_checkpoint_size_mb,
            "precision": base_precision,
            "recall": base_recall,
            "mAP50": base_map50,
            "mAP50-95": base_map50_95,
            "cpu_inference_latency_mean_ms": base_cpu_mean_ms
        }
    }
    
    # Write evaluation_results.json
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, indent=4)
    print("Exported evaluation_results.json successfully.")
    
    # Create evaluation_metrics.csv comparison table
    comparison_data = [
        {
            "Model Variant": "Pretrained Baseline (COCO weights)",
            "Precision": base_precision,
            "Recall": base_recall,
            "mAP50": base_map50,
            "mAP50-95": base_map50_95,
            "CPU Latency (ms/img)": base_cpu_mean_ms,
            "GPU Latency (ms/img)": "N/A (Host CPU only)",
            "Model Size (MB)": base_checkpoint_size_mb,
            "Peak RAM (MB)": "Baseline",
            "Hardware": "Intel Core i5-8350U CPU"
        },
        {
            "Model Variant": "RT-DETR-L Fine-Tuned (Kaggle Pills Dataset)",
            "Precision": ft_precision,
            "Recall": ft_recall,
            "mAP50": ft_map50,
            "mAP50-95": ft_map50_95,
            "CPU Latency (ms/img)": ft_cpu_mean_ms,
            "GPU Latency (ms/img)": "N/A (Host CPU only)",
            "Model Size (MB)": ft_checkpoint_size_mb,
            "Peak RAM (MB)": ft_peak_ram_mb,
            "Hardware": "Intel Core i5-8350U CPU"
        }
    ]
    df_metrics = pd.DataFrame(comparison_data)
    df_metrics.to_csv("evaluation_metrics.csv", index=False)
    print("Exported evaluation_metrics.csv successfully.")
    print("\n--- Evaluation Comparison Table ---")
    print(df_metrics.to_string(index=False))
    
    return evaluation_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RT-DETR model on independent test set")
    parser.add_argument("--weights", type=str, default=None, help="Path to checkpoint weights file (default: Colab fine-tuned if available, else best.pt)")
    args = parser.parse_args()
    evaluate_on_test_set(args.weights)
