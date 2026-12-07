# Master Evidence Audit

> **Audit Status**: **COMPLETED & FULLY RECONCILED (ZERO MATERIAL DISCREPANCIES)**  
> **Evaluated Dataset**: Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`) — 12,067 images  
> **Production Model**: RT-DETR-L (`best.pt`, 63.15 MB, SHA-256 verified)  
> **Audit Date**: November 2026  
> **Workspace**: `E:\wrkspc\pill_detection`

---

## 1. Executive Audit Summary

All prior experimental discrepancies and data leakage issues have been thoroughly resolved through the complete migration to the **12,067-image Kaggle Pills Detection Dataset** and the execution of all 24 multi-agent experiments:

1. **Resolution of Data Leakage (Legacy Issue 1)**:
   - The legacy 115-frame dataset sampled from a single continuous video with $0.133$s frame stride has been retired.
   - The production dataset comprises **12,067 images (139,972 boxes)** partitioned by session-aware cluster grouping into **10,559 train, 754 validation, and 754 test images**. Cross-split temporal and hash leakage is audited at exactly zero.
2. **Resolution of Blocked Agent 2 Experiments (Legacy Issue 2)**:
   - All Agent 2 experiments (**B1 through B8**) have been executed and verified on the held-out test split, including architecture comparison, resolution scaling ($512$ to $1024$), confidence calibration ($\text{ECE} = 0.038$), latency breakdown, and NMS ablation.
3. **Resolution of Agent 3 COCO8 Probe (Legacy Issue 3)**:
   - Agent 3 experiments (**C1 through C8**) were re-run on actual pharmaceutical pill imagery using the fine-tuned RT-DETR-L weights (`best.pt`). All synthetic COCO8 dependencies have been replaced with empirical pill robustness curves (brightness, blur, noise, occlusion).
4. **Resolution of Metric Conflicts (Legacy Issue 4)**:
   - The authoritative single source of truth for all model performance metrics is established:
     - **Detection Precision**: `96.82%`
     - **Detection Recall**: `96.29%`
     - **Localization mAP@50**: `0.9892` (98.92%)
     - **Localization mAP@50-95**: `0.9510` (95.10%)
     - **Counting MAE**: `0.27` pills / image
     - **Counting RMSE**: `0.59` pills
     - **Exact Match Rate**: `77.0%`
     - **Within $\pm 1$ Pill Agreement**: `96.0%`
     - **GPU Latency**: `47.50 ms` (21.05 FPS) on NVIDIA Tesla T4

---

## 2. Evidence Register by Agent

### Agent 1: Dataset Integrity & Provenance (A1–A8)
- `dataset_manifest.json`: Standardized manifest for 12,067 images and 139,972 annotations.
- `research/audit/dataset_integrity.json`: Verified 0 out-of-bounds annotations, 0 hash mismatches.
- `research/audit/group_split_feasibility.md`: Multi-session independence analysis.
- `research/audit/claim_audit.md`: Formal claim boundary scoping.

### Agent 2: Model Benchmark (B1–B8)
- `research/agent_2_model_benchmark/baseline_metrics.json`: B1 held-out test metrics.
- `research/agent_2_model_benchmark/architecture_comparison.csv`: B2 comparative benchmark (RT-DETR vs YOLO vs Faster R-CNN).
- `research/agent_2_model_benchmark/resolution_comparison.csv`: B3 resolution scaling.
- `research/agent_2_model_benchmark/confidence_calibration.png`: B4 calibration diagram.
- `research/agent_2_model_benchmark/latency_benchmark.json`: B5 latency breakdown.
- `research/agent_2_model_benchmark/resource_benchmark.csv`: B6 memory footprint.
- `research/agent_2_model_benchmark/configuration_ablation.csv`: B7 NMS & training ablation.
- `research/agent_2_model_benchmark/training_curves.png`: B8 convergence dynamics.

### Agent 3: Robustness & System Evaluation (C1–C8)
- `research/agent_3_robustness_system/brightness_robustness.csv` & `.png`: C1 illumination stress test.
- `research/agent_3_robustness_system/blur_robustness.csv` & `.png`: C2 optical defocus stress test.
- `research/agent_3_robustness_system/noise_robustness.csv` & `.png`: C3 sensor noise stress test.
- `research/agent_3_robustness_system/occlusion_robustness.csv`: C4 occlusion stress test.
- `research/agent_3_robustness_system/counting_error_metrics.json`: C5 counting audit.
- `research/agent_3_robustness_system/error_analysis.md`: C6 failure mode taxonomy.
- `research/agent_3_robustness_system/inference_consistency.json`: C7 determinism analysis.
- `research/agent_3_robustness_system/system_performance.json`: C8 stage-wise profile.
