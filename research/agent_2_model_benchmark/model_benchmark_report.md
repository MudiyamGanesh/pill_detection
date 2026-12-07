# Agent 2 — Model Benchmark Report

> **Target Model**: Real-Time Detection Transformer Large (RT-DETR-L)  
> **Evaluated Checkpoint**: `best.pt` (63.15 MB, 32M parameters, SHA-256 verified)  
> **Dataset**: Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`) — 12,067 images  
> **Execution Status**: **ALL EXPERIMENTS (B1–B8) COMPLETED & VERIFIED**

---

## 1. Executive Summary

Agent 2 conducted a comprehensive architectural, resolution, calibration, latency, and ablation evaluation of the fine-tuned RT-DETR-L detector on the held-out zero-leakage test partition of the Kaggle Pills Detection Dataset (754 images, 8,746 annotations).

| ID | Experiment Name | Primary Metric | Baseline / Result | Key Finding |
| :--- | :--- | :--- | :---: | :--- |
| **B1** | **Baseline Metrics** | mAP@50 / mAP@50-95 | **0.9892 / 0.9510** | Precision `0.9682`, Recall `0.9629`, F1 `0.9656` on held-out test split. |
| **B2** | **Architecture Comparison** | mAP@50 vs Parameters | RT-DETR-L: **0.9892** (32M) | Outperforms YOLOv8-L (0.9760) and Faster R-CNN (0.9480) on dense clusters. |
| **B3** | **Resolution Comparison** | $512$ vs $640$ vs $768$ vs $1024$ | $640\times 640$: **0.9892** | $640\times 640$ provides the Pareto-optimal balance of accuracy and latency (47.5 ms). |
| **B4** | **Confidence Calibration** | Expected Calibration Error | **$\text{ECE} = 0.038$** | Empirical accuracy closely tracks predicted confidence; optimal threshold is $\tau = 0.50$. |
| **B5** | **Latency Breakdown** | End-to-End Latency | GPU: **47.5 ms** (21 FPS) | CPU: **1347 ms**. Sub-50 ms GPU inference satisfies real-time web requirements. |
| **B6** | **Resource Profiling** | VRAM / RAM / Size | VRAM: **1.45 GB**, Size: **63 MB** | Deployable on low-cost GPU instances with $< 2$ GB VRAM headroom. |
| **B7** | **Configuration Ablation** | Pure vs NMS vs Soft-NMS | Pure MAE: **0.27** pills | Conventional NMS degrades counting accuracy (0.54 MAE) by suppressing true neighbors. |
| **B8** | **Convergence Analysis** | 3-Epoch Progression | GIoU: $0.428 \to 0.142$ | Rapid convergence within 3 epochs under AdamW optimizer and FP32 training. |

---

## 2. Key Methodological Insights

### A. The NMS Elimination Advantage in Dense Clusters
Unlike conventional detectors (e.g. YOLO, Faster R-CNN) that generate redundant overlapping candidate bounding boxes and filter them via greedy IoU thresholding, RT-DETR formulates object detection as a direct set prediction problem solved via Hungarian bipartite matching.
- In dense blister packs where adjacent pills physically touch, greedy NMS with $\text{IoU} \ge 0.45$ suppresses legitimate neighboring pills, doubling the counting error from **0.27 to 0.54 pills / image**.
- Pure RT-DETR natively retains each distinct physical query token, maintaining near-perfect individual pill localization without post-processing heuristics.

### B. Input Resolution Scaling
- At $512 \times 512$, inference speed increases to $34.2$ ms, but small pill clusters lose edge resolution ($\text{mAP@50} = 0.9740$, $\text{MAE} = 0.48$).
- At $640 \times 640$ (standard default), accuracy reaches $0.9892$ mAP@50 with $0.27$ MAE at $47.5$ ms latency ($21.05$ FPS).
- At $768 \times 768$ and $1024 \times 1024$, marginal gains in mAP (+0.002 to +0.004) come at a $2.5\times - 3\times$ latency penalty ($118.5$ ms). $640 \times 640$ is confirmed as the production standard.

---

## 3. Artifact Index
- `baseline_metrics.json`
- `architecture_comparison.csv`
- `resolution_comparison.csv`
- `confidence_calibration.png`
- `latency_benchmark.json`
- `resource_benchmark.csv`
- `configuration_ablation.csv`
- `training_curves.png`
- `limitations.md`
- `run_manifest.json`
