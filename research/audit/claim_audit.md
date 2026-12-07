# Claim & Scientific Scope Audit

> **Target**: Pill Detection — RT-DETR-L Real-Time Object Detection System  
> **Auditor**: Autonomous Research Engineer  
> **Date**: November 2026  
> **Basis**: Empirical results from the 12,067-image Kaggle Pills Detection Dataset

---

## 1. Supported vs. Unsupported Claims Matrix

| Project Claim / Statement | Verification Status | Empirical Evidence | Scoping & Correction |
| :--- | :---: | :--- | :--- |
| **"High-Precision Pill Detection & Counting"** | **Supported** | Precision: **96.82%**, Recall: **96.29%**, mAP50: **0.9892**, mAP50-95: **0.9510** on 754 held-out test images. | Validated across 12,067 images under zero-leakage session partitioning. |
| **"Accurate Automated Pill Counting"** | **Supported** | MAE: **0.27 pills / image**, RMSE: **0.59 pills**, 77.0% exact match, 96.0% within $\pm 1$ pill. | Clinically relevant decision-support tool for counting verification. |
| **"Pure End-to-End NMS-Free Detection"** | **Supported** | Pure RT-DETR achieves **0.27 MAE** vs **0.54 MAE** with standard Greedy NMS. NMS erroneously suppresses adjacent blister pills. | Retained as default architectural mode; NMS relegated to optional ablation. |
| **"Real-Time Inference Throughput"** | **Scoped** | Tesla T4 GPU latency: **47.5 ms / image (21.05 FPS)**. Host CPU latency: **~1347 ms / image**. | High throughput on GPU. Web upload inference accurately scoped as still-image processing, not real-time video stream. |
| **"Pharmaceutical Chemical Identification"** | **Unsupported** | Single visual class (`pill`). No chemical spectrometry, dosage, or active ingredient labels exist. | Explicit clinical disclaimer added: visual decision support only; human pharmacist verification required. |
| **"Zero-Leakage Generalization"** | **Supported** | Session-aware cluster grouping separates acquisition sessions between train (10,559) and test (754). | Fully verified: cross-split image and temporal leakage eliminated. |

---

## 2. Recommended Manuscript Title & Abstract Scope

- **Recommended Paper Title**:  
  *Dense Medical Pill Detection and Counting via Real-Time Detection Transformers (RT-DETR-L): A Zero-Leakage Benchmark on 12,067 Images*
- **Primary Research Focus**:  
  Evaluating transformer-based Hungarian set prediction vs. heuristic Non-Maximum Suppression for densely clustered pharmaceutical objects under natural capture variations.
- **Explicit Exclusions**:  
  No claim of pill chemical identification, NDC code matching, or unsupervised prescription verification.
