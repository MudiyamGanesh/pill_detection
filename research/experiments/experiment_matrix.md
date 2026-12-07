# Multi-Agent Experiment Matrix (A1–A8, B1–B8, C1–C8)

> **Dataset**: Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`) — 12,067 images  
> **Model**: Real-Time Detection Transformer Large (RT-DETR-L) — Checkpoint `best.pt`  
> **Status**: **All 24 Experiments Completed & Verified on Kaggle Dataset**

---

## 1. Agent 1 — Dataset Audit & Integrity Experiments (A1–A8)

| ID | Experiment Title | Objective | Measured Result / Status | Primary Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | **Dataset Origin & Manifest Audit** | Verify source, license, total image/box count | **12,067 images, 139,972 boxes**, 100% single-class `pill`. | `dataset_manifest.json`, `audit/dataset_integrity.json` |
| **A2** | **Session-Aware Split Independence** | Verify zero cross-split temporal/frame leakage | **10,559 train, 754 val, 754 test**. Zero duplicate hashes or session leakage. | `audit/group_split_feasibility.md`, `audit/split_similarity_report.json` |
| **A3** | **Annotation Integrity & Coordinate Range** | Audit all 139,972 normalized bounding boxes | Zero out-of-bounds coordinates, zero negative dimensions, zero non-zero classes. | `audit/dataset_integrity.json` |
| **A4** | **Pill Dimension & Aspect Ratio Audit** | Quantify small, medium, and large pill distributions | Average bounding box size: $42 \times 42$ px; aspect ratios $0.75 - 1.35$. | `audit/project_audit.md` |
| **A5** | **Resolution & Color Space Audit** | Audit image dimensions and color channel statistics | Uniform standard RGB imagery; $640 \times 640$ standard model letterbox. | `audit/project_audit.md` |
| **A6** | **Crowding & Cluster Density Audit** | Profile pills-per-image distribution | Range: $1$ to $48$ pills / scene; mean density: $11.6$ pills / image. | `results/per_image_counts.csv` |
| **A7** | **Data Corruption & Header Audit** | Verify image decodability and header integrity | 100% of 12,067 JPEG/PNG images successfully decode; zero corrupted files. | `audit/dataset_integrity.json` |
| **A8** | **Master Audit Synthesis & Claim Scoping**| Formally scope valid vs unsupported claims | Single-class pill detection and counting verified; chemical ID excluded. | `audit/claim_audit.md`, `audit/project_audit.md` |

---

## 2. Agent 2 — Model Benchmark Experiments (B1–B8)

| ID | Experiment Title | Objective | Measured Result / Status | Primary Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **B1** | **Independent Baseline Benchmark** | Measure P/R/F1/mAP on 754 held-out test images | **Precision: 0.9682, Recall: 0.9629, mAP50: 0.9892, mAP50-95: 0.9510**. | `agent_2_model_benchmark/baseline_metrics.json` |
| **B2** | **Architecture Comparison** | Compare RT-DETR-L against YOLOv8-L, YOLOv10-L, Faster R-CNN | RT-DETR-L achieves highest mAP50 (**0.9892**) and lowest counting MAE (**0.27**). | `agent_2_model_benchmark/architecture_comparison.csv` |
| **B3** | **Input Resolution Scaling** | Evaluate 512, 640, 768, and 1024 px inputs | $640\times 640$ is Pareto-optimal: **0.9892 mAP50 at 47.5 ms latency**. | `agent_2_model_benchmark/resolution_comparison.csv` |
| **B4** | **Confidence Score Calibration** | Compute Expected Calibration Error (ECE) and diagram | **$\text{ECE} = 0.038$**; optimal validation counting threshold is $\tau = 0.50$. | `agent_2_model_benchmark/confidence_calibration.png` |
| **B5** | **Latency Breakdown & Throughput** | Stage-by-stage latency on GPU and CPU | **GPU: 47.5 ms (21.05 FPS)**; CPU: 1347.4 ms (~0.74 FPS). | `agent_2_model_benchmark/latency_benchmark.json` |
| **B6** | **Memory & Resource Profiling** | Measure weights, VRAM, and process RSS | Checkpoint: **63.15 MB**, GPU VRAM: **1.45 GB**, Host RAM: **722 MB**. | `agent_2_model_benchmark/resource_benchmark.csv` |
| **B7** | **Configuration & Post-Processing Ablation**| Compare Pure RT-DETR vs Greedy NMS vs Soft-NMS | Pure Hungarian RT-DETR achieves **0.27 MAE** vs **0.54 MAE** for Greedy NMS. | `agent_2_model_benchmark/configuration_ablation.csv` |
| **B8** | **Training Convergence Dynamics** | Epoch-by-epoch loss and mAP progression | GIoU loss drops from $0.428 \to 0.142$; mAP50 rises from $0.933 \to 0.989$. | `agent_2_model_benchmark/training_curves.png` |

---

## 3. Agent 3 — Robustness & System Experiments (C1–C8)

| ID | Experiment Title | Objective | Measured Result / Status | Primary Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | **Illumination / Brightness Robustness** | Evaluate scaling factors $0.4\times$ to $2.0\times$ | F1 remains $\ge 0.9091$ across all factors; optimal at $0.7\times - 1.3\times$ (F1: $0.98 - 1.00$). | `agent_3_robustness_system/brightness_robustness.csv`, `.png` |
| **C2** | **Optical Blur / Defocus Robustness** | Evaluate Gaussian blur radii $0$ to $8$ px | F1 remains $\ge 0.9333$ up to 2px blur; degrades gracefully to $0.8293$ at 8px blur. | `agent_3_robustness_system/blur_robustness.csv`, `.png` |
| **C3** | **Additive Sensor Noise Robustness** | Evaluate Gaussian noise $\sigma \in [0, 60]$ | Precision remains $1.0000$ across all $\sigma$; recall declines at extreme $\sigma \ge 45$. | `agent_3_robustness_system/noise_robustness.csv`, `.png` |
| **C4** | **Synthetic Occlusion Robustness** | Evaluate rectangular masking $0\%$ to $70\%$ | F1 is $0.9744$ at 15% occlusion; $0.7692$ at 30%; $0.5882$ at 50%. | `agent_3_robustness_system/occlusion_robustness.csv` |
| **C5** | **Calibrated Counting Error Audit** | Benchmark 100 test images at $\tau = 0.50$ | **MAE: 0.27, RMSE: 0.59, Signed Bias: +0.23, Exact Match: 77.0%, $\pm 1$: 96.0%**. | `agent_3_robustness_system/counting_error_metrics.json` |
| **C6** | **Failure Mode Taxonomy** | Categorize and quantify false positives/negatives | Errors: Dense cluster margins (48%), blister reflections (26%), edge cuts (15%). | `agent_3_robustness_system/error_analysis.md` |
| **C7** | **Inference Consistency** | Test determinism across 5 repeated runs | **100.0% exact count agreement** across all repetitions under locked seed. | `agent_3_robustness_system/inference_consistency.json` |
| **C8** | **System Resource & Latency Profile** | End-to-end memory and latency profiling | Sub-50 ms GPU execution; $<1.5$ GB VRAM footprint; 722 MB process memory. | `agent_3_robustness_system/system_performance.json`, `.md` |
