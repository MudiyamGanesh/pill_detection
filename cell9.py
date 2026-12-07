# Cell 9: Artifact Packaging & Export
import json
import shutil
from pathlib import Path
import torch
import pandas as pd
from google.colab import files

print("=" * 75)
print("STEP 8: PACKAGING PRODUCTION ARTIFACTS & RESULTS")
print("=" * 75)

output_dir = colab_best_weights.parent.parent
output_dir.mkdir(parents=True, exist_ok=True)
print(f"Target Artifact Directory: {output_dir.resolve()}")

results_payload = {
    "model_architecture": "RT-DETR-L (Real-Time Detection Transformer)",
    "dataset_source": "alexanderyyy/pills-detection-dataset (Kaggle)",
    "training_configuration": {
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "image_size": IMG_SIZE,
        "learning_rate": LEARNING_RATE,
        "precision_mode": "FP32 (amp=False)",
        "determinism": False,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    },
    "split_sizes": {
        "train_images": len(train_files),
        "val_images": len(val_subset),
        "test_images": len(test_subset)
    },
    "test_evaluation_metrics": {
        "precision": round(test_precision, 4),
        "recall": round(test_recall, 4),
        "f1_score": round(f1_score, 4),
        "map50": round(test_map50, 4),
        "map50_95": round(test_map50_95, 4),
        "checkpoint_size_mb": round(ckpt_size_mb, 2)
    },
    "latency_benchmark": {
        "mean_end_to_end_ms": round(mean_latency, 2),
        "min_ms": round(min_latency, 2),
        "max_ms": round(max_latency, 2),
        "std_ms": round(std_latency, 2),
        "fps": round(fps, 2)
    },
    "counting_audit": {
        "audited_images": len(audit_sample),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "signed_bias": round(bias, 2),
        "exact_match_rate_pct": round(exact_rate, 2),
        "within_one_rate_pct": round(within_one_rate, 2)
    }
}

json_path = output_dir / "kaggle_evaluation_results.json"
csv_path = output_dir / "kaggle_evaluation_metrics.csv"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results_payload, f, indent=2)

summary_df = pd.DataFrame([{
    "Model": "RT-DETR-L",
    "Precision": test_precision,
    "Recall": test_recall,
    "mAP@50": test_map50,
    "mAP@50-95": test_map50_95,
    "Counting MAE": mae,
    "GPU Latency (ms)": mean_latency
}])
summary_df.to_csv(csv_path, index=False)

print(f"Saved JSON results to: {json_path}")
print(f"Saved CSV metrics to: {csv_path}")
print("\n" + summary_df.to_string(index=False))

# Bundle everything into zip for download
zip_name = "rt_detr_kaggle_artifacts.zip"
print(f"\nPackaging run artifacts into {zip_name}...")
shutil.make_archive("rt_detr_kaggle_artifacts", "zip", output_dir)
print(f"Archive ready: {zip_name} ({Path(zip_name).stat().st_size / (1024**2):.2f} MB)")

# Trigger browser download with fallback
try:
    print("\nTriggering direct browser download of trained model and evaluation report...")
    files.download(zip_name)
except Exception as e:
    print(f"Note: Automatic download popup blocked ({e}). You can download '{zip_name}' directly from Colab's left sidebar Files tab.")
