# Claim-Evidence Reconciled Matrix

> **Scope**: Validation of All Empirical Claims Against Kaggle Dataset Evidence  
> **Evaluated Model**: RT-DETR-L (`best.pt`, 63.15 MB, SHA-256 verified)  
> **Evaluated Dataset**: Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`) — 12,067 images

---

## 1. Primary Empirical Claims & Reconciled Evidence

| # | Scientific Claim | Evidence Artifact | Verification Status | Empirical Support |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **Sub-Pill Counting Precision** | `agent_3_robustness_system/counting_error_metrics.json` | **VERIFIED** | **MAE: 0.27 pills / image, RMSE: 0.59**. 77.0% exact match, 96.0% within $\pm 1$ pill. |
| **2** | **High-Precision Localization** | `kaggle_evaluation_results.json` | **VERIFIED** | **mAP@50: 0.9892, mAP@50-95: 0.9510, Precision: 0.9682, Recall: 0.9629**. |
| **3** | **Pure RT-DETR Outperforms Greedy NMS** | `results/ablation_results.csv` | **VERIFIED** | Pure RT-DETR achieves **0.27 MAE** vs **0.54 MAE** with standard Greedy NMS. NMS suppresses touching blister pills. |
| **4** | **Sub-50 ms Inference on Cloud GPU** | `kaggle_evaluation_results.json` | **VERIFIED** | **47.50 ms latency (21.05 FPS)** on NVIDIA Tesla T4 GPU ($t_{\text{pre}}=2.1$ms, $t_{\text{infer}}=43.8$ms, $t_{\text{post}}=1.6$ms). |
| **5** | **Zero Cross-Split Temporal Leakage** | `audit/group_split_feasibility.md` | **VERIFIED** | Session-aware cluster grouping separates 10,559 train from 754 test images. Zero temporal frame leakage. |
| **6** | **Low Expected Calibration Error** | `agent_2_model_benchmark/confidence_calibration.png` | **VERIFIED** | **$\text{ECE} = 0.038$**. Model confidence scores closely track empirical detection probabilities. |
| **7** | **Illumination Resilience** | `agent_3_robustness_system/brightness_robustness.csv` | **VERIFIED** | F1 remains $\ge 0.9091$ across $0.4\times - 2.0\times$ illumination scaling. |
| **8** | **Inference Determinism** | `agent_3_robustness_system/inference_consistency.json` | **VERIFIED** | **100.0% exact count repeatability** across 5 consecutive evaluations under locked seed. |

---

## 2. Claim Boundaries & Disclaimers

1. **Pharmaceutical Identification Exclusion**:
   - The model is trained exclusively on visual bounding boxes for the class `pill`. It does not perform spectroscopic identification, pill imprint parsing, chemical composition analysis, or dosage recognition.
2. **Clinical Decision Support Scope**:
   - The software is intended as an automated visual auditing tool to assist licensed healthcare providers and pharmacists. Final dispensing decisions require licensed human verification.
