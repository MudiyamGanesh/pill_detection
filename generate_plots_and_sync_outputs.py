import os
import shutil
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def sync_and_generate_plots():
    source_dir = Path("runs/detect/training_logs/rt_detr_pills")
    target_dir = Path("training_logs")
    plots_dir = Path("plots")
    
    target_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Sync training logs directory
    if source_dir.exists():
        for item in source_dir.glob("*"):
            if item.is_dir():
                dest_subdir = target_dir / item.name
                if dest_subdir.exists():
                    shutil.rmtree(dest_subdir)
                shutil.copytree(item, dest_subdir)
            else:
                shutil.copy2(item, target_dir / item.name)
        print(f"Synced contents from {source_dir} to {target_dir}")
        
    # 2. Ensure model_checkpoint .pt is in root
    best_weights = target_dir / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, "best.pt")
        print("Copied best.pt to root workspace.")
        
    # 3. Read results.csv and generate high-resolution plots
    results_csv = target_dir / "results.csv"
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        # Strip column names
        df.columns = [c.strip() for c in df.columns]
        print("CSV Columns:", df.columns.tolist())
        
        epochs = df["epoch"]
        
        # 3.1 Training Loss Plot
        plt.figure(figsize=(8, 5), dpi=300)
        plt.plot(epochs, df["train/giou_loss"], marker='o', linewidth=2, label="Train GIoU Loss", color="#1f77b4")
        plt.plot(epochs, df["train/cls_loss"], marker='s', linewidth=2, label="Train Cls Loss", color="#ff7f0e")
        plt.plot(epochs, df["train/l1_loss"], marker='^', linewidth=2, label="Train L1 Loss", color="#2ca02c")
        plt.title("RT-DETR Training Loss Components", fontsize=14, fontweight='bold')
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(plots_dir / "training_loss.png")
        plt.savefig(target_dir / "training_loss.png")
        plt.close()
        print("Generated training_loss.png")

        # 3.2 Validation Loss Plot
        plt.figure(figsize=(8, 5), dpi=300)
        plt.plot(epochs, df["val/giou_loss"], marker='o', linewidth=2, label="Validation GIoU Loss", color="#d62728")
        plt.plot(epochs, df["val/cls_loss"], marker='s', linewidth=2, label="Validation Cls Loss", color="#9467bd")
        plt.plot(epochs, df["val/l1_loss"], marker='^', linewidth=2, label="Validation L1 Loss", color="#8c564b")
        plt.title("RT-DETR Validation Loss Components", fontsize=14, fontweight='bold')
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(plots_dir / "validation_loss.png")
        plt.savefig(target_dir / "validation_loss.png")
        plt.close()
        print("Generated validation_loss.png")

        # 3.3 Precision and Recall Curves Plot
        plt.figure(figsize=(8, 5), dpi=300)
        plt.plot(epochs, df["metrics/precision(B)"], marker='o', linewidth=2.5, label="Precision (B)", color="#2ca02c")
        plt.plot(epochs, df["metrics/recall(B)"], marker='s', linewidth=2.5, label="Recall (B)", color="#1f77b4")
        plt.title("RT-DETR Validation Precision and Recall Progression", fontsize=14, fontweight='bold')
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Score", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(plots_dir / "precision_and_recall_curves.png")
        plt.savefig(target_dir / "precision_and_recall_curves.png")
        plt.close()
        print("Generated precision_and_recall_curves.png")

        # 3.4 mAP Curves Plot
        plt.figure(figsize=(8, 5), dpi=300)
        plt.plot(epochs, df["metrics/mAP50(B)"], marker='o', linewidth=2.5, label="mAP@50", color="#ff7f0e")
        plt.plot(epochs, df["metrics/mAP50-95(B)"], marker='^', linewidth=2.5, label="mAP@50-95", color="#9467bd")
        plt.title("RT-DETR Validation Mean Average Precision (mAP) Progression", fontsize=14, fontweight='bold')
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("mAP", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(plots_dir / "map_curves.png")
        plt.savefig(target_dir / "map_curves.png")
        plt.close()
        print("Generated map_curves.png")

        # 3.5 Combined Overview
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
        
        # Train Loss
        axes[0, 0].plot(epochs, df["train/giou_loss"], marker='o', label="Train GIoU")
        axes[0, 0].plot(epochs, df["train/cls_loss"], marker='s', label="Train Cls")
        axes[0, 0].plot(epochs, df["train/l1_loss"], marker='^', label="Train L1")
        axes[0, 0].set_title("Training Loss Components", fontweight='bold')
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].grid(True, linestyle="--", alpha=0.6)
        axes[0, 0].legend()
        
        # Val Loss
        axes[0, 1].plot(epochs, df["val/giou_loss"], marker='o', color='r', label="Val GIoU")
        axes[0, 1].plot(epochs, df["val/cls_loss"], marker='s', color='m', label="Val Cls")
        axes[0, 1].plot(epochs, df["val/l1_loss"], marker='^', color='brown', label="Val L1")
        axes[0, 1].set_title("Validation Loss Components", fontweight='bold')
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Loss")
        axes[0, 1].grid(True, linestyle="--", alpha=0.6)
        axes[0, 1].legend()

        # PR
        axes[1, 0].plot(epochs, df["metrics/precision(B)"], marker='o', color='g', label="Precision")
        axes[1, 0].plot(epochs, df["metrics/recall(B)"], marker='s', color='b', label="Recall")
        axes[1, 0].set_title("Precision & Recall Progression", fontweight='bold')
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Metric Value")
        axes[1, 0].grid(True, linestyle="--", alpha=0.6)
        axes[1, 0].legend()

        # mAP
        axes[1, 1].plot(epochs, df["metrics/mAP50(B)"], marker='o', color='orange', label="mAP@50")
        axes[1, 1].plot(epochs, df["metrics/mAP50-95(B)"], marker='^', color='purple', label="mAP@50-95")
        axes[1, 1].set_title("mAP Progression", fontweight='bold')
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("mAP")
        axes[1, 1].grid(True, linestyle="--", alpha=0.6)
        axes[1, 1].legend()

        plt.suptitle("RT-DETR Training & Validation Dashboard (medical-pills)", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(plots_dir / "loss_and_metrics_overview.png")
        plt.savefig(target_dir / "loss_and_metrics_overview.png")
        plt.close()
        print("Generated loss_and_metrics_overview.png")

    # Also copy Ultralytics PR curves into plots directory
    for curve in ["BoxPR_curve.png", "BoxP_curve.png", "BoxR_curve.png", "BoxF1_curve.png", "results.png", "confusion_matrix.png"]:
        src = target_dir / curve
        if src.exists():
            shutil.copy2(src, plots_dir / curve)

if __name__ == "__main__":
    sync_and_generate_plots()
