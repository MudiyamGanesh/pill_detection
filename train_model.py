"""
RT-DETR Training Script
Trains or fine-tunes RT-DETR-L on the pills dataset (Kaggle Dataset / dataset.yaml).
Default parameters match the canonical baseline run documented in training_provenance.json.
"""

import os
import sys
import time
import argparse
from pathlib import Path
import psutil
import torch
from ultralytics import RTDETR

def train_rtdetr(epochs=1, batch=4, imgsz=640, seed=42, device="cpu"):
    print("=== Starting RT-DETR Model Training ===")
    print(f"Configuration: epochs={epochs}, batch={batch}, imgsz={imgsz}, seed={seed}, device='{device}'")
    
    weights_path = Path("rtdetr-l.pt")
    if not weights_path.exists():
        raise FileNotFoundError(f"Base weights not found at {weights_path.resolve()}")
        
    dataset_yaml = Path("dataset.yaml")
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset configuration not found at {dataset_yaml.resolve()}")

    mem_before = psutil.virtual_memory()
    print(f"RAM before training: {mem_before.used / (1024**2):.1f} MB used, {mem_before.available / (1024**2):.1f} MB available")
    
    model = RTDETR(str(weights_path))
    
    start_time = time.time()
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        workers=0,  # Single-process data loading to prevent Windows subprocess RAM spikes
        seed=seed,
        deterministic=True,
        project="training_logs",
        name="rt_detr_pills",
        exist_ok=True,
        pretrained=True,
        device=device,
        save=True,
        save_period=-1,
        plots=True,
        verbose=True
    )
    elapsed_time = time.time() - start_time
    mem_after = psutil.virtual_memory()
    print(f"\nTraining completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes).")
    print(f"RAM after training: {mem_after.used / (1024**2):.1f} MB used, {mem_after.available / (1024**2):.1f} MB available")
    
    exp_dir = Path("training_logs") / "rt_detr_pills"
    weights_dir = exp_dir / "weights"
    best_pt = weights_dir / "best.pt"
    
    print(f"Experiment outputs saved at: {exp_dir.resolve()}")
    print(f"best.pt checkpoint exists: {best_pt.exists()}")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RT-DETR-L on pills dataset")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs (default: 1 for CPU baseline; 20-25 for GPU)")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution (default: 640)")
    parser.add_argument("--device", type=str, default="cpu", help="Device: 'cpu' or '0' (CUDA GPU)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()
    
    train_rtdetr(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
        device=args.device
    )
