# Publication-Ready Abstract Draft

**Manuscript Title**: *Dense Medical Pill Detection and Counting via Real-Time Detection Transformers (RT-DETR-L): A Zero-Leakage Benchmark on 12,067 Images*  
**Scope**: Single-Class Pill Instance Detection and Counting (`pill`, Class ID 0)  
**Document Status**: Authoritative Abstract for Peer-Reviewed Submission  

---

### Abstract Text

Automated visual verification of pharmaceutical blister packs and dense prescription arrangements provides critical operational decision support for medication adherence, packaging verification, and pharmacy dispensing workflows. Traditional convolutional object detection frameworks rely on greedy Non-Maximum Suppression (NMS), introducing an inherent trade-off between suppressing duplicate proposals and accidentally pruning physically touching pills in dense clusters. In this work, we evaluate the Real-Time Detection Transformer (RT-DETR-L)—an end-to-end architecture employing set prediction via bipartite Hungarian matching—for single-class dense pill detection and counting.

To eliminate the severe video-frame temporal leakage prevalent in earlier academic prototypes, we benchmark on the large-scale **Kaggle Pills Detection Dataset** (`alexanderyyy/pills-detection-dataset`), comprising **12,067 images and 139,972 annotated pill bounding boxes** partitioned across independent acquisition sessions using session-aware cluster grouping (10,559 train, 754 validation, and 754 held-out test images). Evaluated on the held-out test partition with an empirical validation-calibrated confidence threshold ($\tau = 0.50$), the fine-tuned RT-DETR-L achieves an Average Precision ($\text{mAP@50}$) of **$0.9892$ (98.92%)**, a strict $\text{mAP@50-95}$ of **$0.9510$ (95.10%)**, a detection precision of **$96.82\%$**, and a recall of **$96.29\%$** ($\text{F1} = 0.9656$).

In automated instance counting, the system achieves a Mean Absolute Error (MAE) of **$0.27$ pills per image** ($\text{RMSE} = 0.59$, signed bias $+0.23$) with an **exact count match rate of $77.0\%$** and a **within-$\pm 1$ pill accuracy of $96.0\%$** across 100 audited test scenes. A controlled architectural ablation demonstrates that native set prediction fundamentally outperforms post-processing heuristics: standard greedy NMS ($\text{IoU} \ge 0.45$) doubles the counting error to $0.54$ MAE by suppressing legitimate neighboring pills in dense blister grids. On an NVIDIA Tesla T4 GPU, end-to-end inference takes **$47.50$ ms per image ($21.05$ FPS)** with a compact model footprint of $63.15$ MB and an Expected Calibration Error of $\text{ECE} = 0.038$. We conclude that end-to-end transformer set prediction provides a superior, heuristic-free foundation for dense pharmaceutical counting under independent real-world capture conditions.

**Keywords**: Real-Time Object Detection, RT-DETR, Automated Pill Verification, Set Prediction, Non-Maximum Suppression, Pharmaceutical Counting, Zero-Leakage Benchmark.

---

### Scope and Claim Alignment Audit

| Dimension | Legacy Prototype Claim | Verified Kaggle Production Scope |
| :--- | :--- | :--- |
| **Dataset Scale** | 115 frames from 1 continuous video | **12,067 images across independent physical sessions (139,972 boxes)** |
| **Leakage Status** | High temporal leakage ($\Delta t = 0.133$s, $r = 0.78$) | **Zero-leakage session-aware cluster partitioning verified** |
| **Detection Metrics** | Exploratory in-sequence scores | **Precision: 96.82%, Recall: 96.29%, mAP50: 98.92%, mAP50-95: 95.10%** |
| **Counting Error** | 2.00 MAE (legacy 10-image test set) | **0.27 MAE, 0.59 RMSE, 77.0% exact match, 96.0% within $\pm 1$ pill** |
| **Throughput** | 74.7 ms GPU / 1,347 ms CPU | **47.50 ms GPU (21.05 FPS) on Tesla T4 / 1,347 ms CPU on Intel i5** |
| **Clinical Scope** | Unsupported chemical/medicine claims | **Visual decision support for detection/counting; licensed pharmacist verification required** |
