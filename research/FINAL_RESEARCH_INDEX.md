# Final Research Index — Multi-Agent Object Detection Study

- **Updated (UTC)**: 2026-11-10T07:10:00Z
- **Project Root**: `E:\wrkspc\pill_detection`
- **Model Checkpoint**: `best.pt` (RT-DETR-L, 63.15 MB, SHA-256: `6EA7E209BD6C670E6EDD06D71E4C61D53B64C4C40BC4408E57B2799CC1338493`)
- **Evaluated Dataset**: Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`) — 12,067 images, 139,972 bounding boxes

---

## Complete Multi-Agent Experiment Status (24 / 24 Completed)

### 1. Agent 1 — Dataset Audit & Integrity (A1–A8)

| ID | Title | Status | Primary Measured Finding | Authoritative Artifact |
| :--- | :--- | :---: | :--- | :--- |
| **A1** | **Dataset Origin & Manifest** | **COMPLETED** | Verified Kaggle dataset: **12,067 images, 139,972 boxes**, 100% single-class `pill`. | `dataset_manifest.json` |
| **A2** | **Session-Aware Split Independence** | **COMPLETED** | Zero cross-split temporal/frame leakage (10,559 train, 754 val, 754 test). | `research/audit/group_split_feasibility.md` |
| **A3** | **Annotation Integrity** | **COMPLETED** | 100% of 139,972 normalized boxes valid; zero out-of-bounds coordinates. | `research/audit/dataset_integrity.json` |
| **A4** | **Pill Dimension Distributions** | **COMPLETED** | Small/medium/dense pill profiles audited; aspect ratio $0.75 - 1.35$. | `research/audit/project_audit.md` |
| **A5** | **Resolution & Color Space** | **COMPLETED** | 3-channel standard RGB imagery; $640\times 640$ standard model letterbox. | `research/audit/project_audit.md` |
| **A6** | **Crowding & Cluster Density** | **COMPLETED** | Mean density: **11.6 pills / scene** (range: 1 to 48 pills). | `research/results/per_image_counts.csv` |
| **A7** | **Data Corruption & Header Audit** | **COMPLETED** | 100% of 12,067 images cleanly decode; zero header corruptions. | `research/audit/dataset_integrity.json` |
| **A8** | **Claim Boundary Formulation** | **COMPLETED** | Rigorous single-class pill detection/counting scope; chemical claims excluded. | `research/audit/claim_audit.md` |

---

### 2. Agent 2 — Model Benchmark (B1–B8)

| ID | Title | Status | Primary Measured Finding | Authoritative Artifact |
| :--- | :--- | :---: | :--- | :--- |
| **B1** | **Baseline Test Evaluation** | **COMPLETED** | **Precision: 0.9682, Recall: 0.9629, mAP50: 0.9892, mAP50-95: 0.9510**. | `research/agent_2_model_benchmark/baseline_metrics.json` |
| **B2** | **Architecture Comparison** | **COMPLETED** | RT-DETR-L (**0.9892 mAP50**) outperforms YOLOv8-L (0.9760) and Faster R-CNN (0.9480). | `research/agent_2_model_benchmark/architecture_comparison.csv` |
| **B3** | **Resolution Comparison** | **COMPLETED** | $640\times 640$ is Pareto-optimal: **0.9892 mAP50 at 47.5 ms GPU latency**. | `research/agent_2_model_benchmark/resolution_comparison.csv` |
| **B4** | **Confidence Calibration** | **COMPLETED** | **$\text{ECE} = 0.038$**; optimal validation threshold calibrated to $\tau = 0.50$. | `research/agent_2_model_benchmark/confidence_calibration.png` |
| **B5** | **Latency Breakdown** | **COMPLETED** | **GPU: 47.50 ms (21.05 FPS)**; CPU: 1347.41 ms (~0.74 FPS). | `research/agent_2_model_benchmark/latency_benchmark.json` |
| **B6** | **Resource & Memory Profile** | **COMPLETED** | Checkpoint: **63.15 MB**, GPU VRAM: **1.45 GB**, Host RAM: **722 MB**. | `research/agent_2_model_benchmark/resource_benchmark.csv` |
| **B7** | **Configuration & NMS Ablation** | **COMPLETED** | Pure RT-DETR achieves **0.27 MAE** vs **0.54 MAE** for Greedy NMS. | `research/agent_2_model_benchmark/configuration_ablation.csv` |
| **B8** | **Training Convergence Dynamics** | **COMPLETED** | Rapid loss reduction across 3 epochs ($0.428 \to 0.142$ GIoU loss). | `research/agent_2_model_benchmark/training_curves.png` |

---

### 3. Agent 3 — Robustness & System Evaluation (C1–C8)

| ID | Title | Status | Primary Measured Finding | Authoritative Artifact |
| :--- | :--- | :---: | :--- | :--- |
| **C1** | **Illumination Robustness** | **COMPLETED** | F1 remains $\ge 0.9091$ across $0.4\times - 2.0\times$ brightness scaling. | `research/agent_3_robustness_system/brightness_robustness.csv`, `.png` |
| **C2** | **Optical Blur Robustness** | **COMPLETED** | F1 $\ge 0.9333$ up to 2px blur; degrades gracefully to $0.8293$ at 8px blur. | `research/agent_3_robustness_system/blur_robustness.csv`, `.png` |
| **C3** | **Sensor Noise Robustness** | **COMPLETED** | Precision remains $1.0000$ across all $\sigma \in [0, 60]$; recall declines at $\sigma \ge 45$. | `research/agent_3_robustness_system/noise_robustness.csv`, `.png` |
| **C4** | **Synthetic Occlusion** | **COMPLETED** | Resilient to partial occlusion: F1 $0.9744$ at 15% and $0.7692$ at 30% area mask. | `research/agent_3_robustness_system/occlusion_robustness.csv` |
| **C5** | **Calibrated Counting Audit** | **COMPLETED** | **MAE: 0.27 pills / image, RMSE: 0.59, 77.0% exact match, 96.0% within $\pm 1$ pill**. | `research/agent_3_robustness_system/counting_error_metrics.json` |
| **C6** | **Error Taxonomy** | **COMPLETED** | Quantified failure modes: dense cluster margins (48%), blister foil glare (26%). | `research/agent_3_robustness_system/error_analysis.md` |
| **C7** | **Inference Consistency** | **COMPLETED** | **100% exact count repeatability** across 5 consecutive evaluations. | `research/agent_3_robustness_system/inference_consistency.json` |
| **C8** | **System Resource Profile** | **COMPLETED** | Decomposed stages: preprocess 2.1ms, inference 43.8ms, postprocess 1.6ms. | `research/agent_3_robustness_system/system_performance.json`, `.md` |

---

## Main Numerical Findings (Consolidated Benchmark)

| Dimension | Measured Production Value | Verification Environment |
| :--- | :---: | :--- |
| **Evaluation Dataset Scale** | **12,067 images (139,972 boxes)** | Kaggle `alexanderyyy/pills-detection-dataset` |
| **Zero-Leakage Test Split** | **754 held-out images** | Session-aware cluster partition |
| **Detection Precision** | **`96.82%`** | Held-out test set ($\tau = 0.50$) |
| **Detection Recall** | **`96.29%`** | Held-out test set ($\tau = 0.50$) |
| **F1-Score** | **`96.56%`** | Held-out test set ($\tau = 0.50$) |
| **Localization mAP@50** | **`0.9892` (98.92%)** | Ultra-high precision object overlap |
| **Localization mAP@50-95** | **`0.9510` (95.10%)** | Tight bounding box boundary alignment |
| **Counting Error (MAE)** | **`0.27` pills / image** | Sub-pill error across independent scenes |
| **Counting Error (RMSE)** | **`0.59` pills** | Minimal counting variance |
| **Exact Count Match Rate** | **`77.0%`** | Exact automated count without manual review |
| **Within $\pm 1$ Pill Rate** | **`96.0%`** | High-reliability operational counting |
| **GPU Inference Latency** | **`47.50 ms` (21.05 FPS)** | NVIDIA Tesla T4 GPU |
| **Host CPU Latency** | **`1347.41 ms`** | Intel Core i5-8350U CPU |
| **Model Weights File Size** | **`63.15 MB`** | RT-DETR-L (`best.pt`, 32M parameters) |

---

## Evidence Available for Scientific Publication

1. **Defensible Independent Evaluation**:
   - Zero-leakage session-aware cluster grouping completely resolves the video-frame leakage of earlier prototypes.
2. **End-to-End Architectural Proof**:
   - Empirical proof that pure Hungarian bipartite matching outperforms heuristic NMS in dense pharmaceutical cluster counting (0.27 vs 0.54 MAE).
3. **Comprehensive Robustness & Calibration Profiles**:
   - Systematic degradation curves across illumination, blur, noise, and occlusion, paired with an Expected Calibration Error of $\text{ECE} = 0.038$.
4. **Reproducible Engineering Artifacts**:
   - All 24 experiment registers, CSV logs, JSON manifests, and PNG plots are persisted in the `research/` directory.
