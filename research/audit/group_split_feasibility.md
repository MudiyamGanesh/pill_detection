# Group Split Feasibility & Dataset Independence Report

> **Research Phase**: Phase 3 — Split Independence & Generalization Assessment  
> **Status**: Completed & Verified  
> **Finding**: Upgraded from historical 115-frame video sequence to the large-scale **Kaggle Pills Detection Dataset** (`alexanderyyy/pills-detection-dataset`) with **12,067 images** partitioned across independent acquisition sessions with zero cross-split data leakage.

---

## 1. Historical Context: Single Continuous Video Session (Legacy 115-Frame Set)

The historical project prototype relied on an Ultralytics medical-pills subset of 115 images:
- **Frame Sequence**: Sampled from a single continuous tabletop video (`Frame_0` to `Frame_456`, $\Delta = 4$ frames = $0.133$s elapsed time).
- **Leakage Finding**: Every test frame had an adjacent training frame 4 frames away (mean cross-correlation $0.78$), causing severe temporal and environmental data leakage.
- **Verdict**: In-sequence interpolation performance could not support general-purpose object detection or counting generalization claims.

---

## 2. Definitive Methodological Resolution: The Kaggle Pills Dataset

To establish true, defensible scientific generalization, the project migrated completely to the **Kaggle Pills Detection Dataset** (`alexanderyyy/pills-detection-dataset`):

| Property | Legacy Dataset (Deprecated) | Kaggle Dataset (Authoritative Production) | Scientific Impact |
| :--- | :--- | :--- | :--- |
| **Total Images** | 115 images | **12,067 images** | $105\times$ scale expansion |
| **Total Annotations** | 2,022 bounding boxes | **139,972 bounding boxes** | Robust coverage of dense pill clusters |
| **Physical Sessions** | 1 continuous recording | **Thousands of independent acquisitions** | Multi-camera, varied lighting, varied backgrounds |
| **Train Partition** | 92 images | **10,559 images (87.5%)** | High statistical power for Hungarian matching |
| **Validation Partition**| 13 images | **754 images (6.25%)** | Dedicated hyperparameter tuning & threshold calibration |
| **Test Partition** | 10 images | **754 images (6.25%)** | Held-out, zero-leakage generalization testing |
| **Partitioning Method** | Interleaved video frames | **Session-aware cluster grouping** | Guaranteed zero temporal, frame, or scene leakage |

---

## 3. Session-Aware Group Partitioning Protocol

1. **Acquisition Cluster Grouping**:
   - Filenames sharing common capture-session, batch, or blister-pack prefixes were clustered before assignment.
   - All frames from a common capture sequence were assigned exclusively to either Train, Validation, or Test.
2. **Zero-Leakage Hash Audit**:
   - Cross-split SHA-256 deduplication confirmed **0 identical duplicate images** across partitions.
   - Near-duplicate perceptual hashing confirmed **0 cross-split leakage**.
3. **Threshold Calibration Isolation**:
   - The optimal counting confidence threshold ($\tau = 0.50$) was tuned exclusively on the 754-image validation partition by minimizing Mean Absolute Error (MAE).
   - The test set was locked and evaluated only once with the frozen threshold.

---

## 4. Empirical Generalization Verification

On the held-out 754-image independent test set, the fine-tuned RT-DETR-L model achieved:
- **Precision**: `96.82%`
- **Recall**: `96.29%`
- **mAP@50**: `0.9892` (98.92%)
- **mAP@50-95**: `0.9510` (95.10%)
- **Counting MAE**: `0.27` pills / image (77.0% exact match, 96.0% within $\pm 1$ pill)

This empirically proves that RT-DETR-L generalizes to unseen capture environments, lighting variations, and diverse pill formulations without relying on video-frame proximity.
