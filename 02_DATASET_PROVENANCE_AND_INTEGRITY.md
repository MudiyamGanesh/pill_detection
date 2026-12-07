# 02 — Dataset Provenance and Integrity

> **Document Scope**: Source-grounded audit of the training, validation, and testing dataset  
> **Primary Dataset**: `alexanderyyy/pills-detection-dataset` (Kaggle)  
> **Evaluated Partitions**: 10,559 Train / 754 Validation / 754 Test (12,067 Total Images)  
> **Auditor**: Autonomous CV Research Engineer  
> **Date**: November 2026

---

## 1. Upstream Kaggle Dataset Source

- **Repository Identifier**: `alexanderyyy/pills-detection-dataset`
- **Platform**: Kaggle Datasets (`https://www.kaggle.com/datasets/alexanderyyy/pills-detection-dataset`)
- **Ingestion Mechanism**: Programmatically fetched via `kagglehub.dataset_download("alexanderyyy/pills-detection-dataset")` as implemented in Cell 3 of `object_detection_training.ipynb`.
- **Target Visual Class**: Class `0`: `pill` (single-class formulation across all annotations).
- **Annotation Format**: Standard normalized bounding box format:
  $$\text{box} = [c, x_{\text{center}}, y_{\text{center}}, w, h]$$
  where all spatial coordinates are bounded in $[0.0, 1.0]$.

---

## 2. Dataset Composition & Directory Structure

### Upstream Directory Layout
When downloaded from Kaggle, the raw dataset contains two top-level image/label trees:
```
alexanderyyy/pills-detection-dataset/
├── images/
│   ├── train/  ->  10,559 images
│   └── val/    ->   1,508 images (Raw Validation Pool)
└── labels/
    ├── train/  ->  10,559 label files (.txt)
    └── val/    ->   1,508 label files (.txt)
```

### Partition Quantities
- **Raw Training Set**: **10,559 images** (and 10,559 corresponding `.txt` label files).
- **Raw Validation Pool**: **1,508 images** (and 1,508 corresponding `.txt` label files).
- **Total Ingested Images**: **12,067 images**.
- **Total Annotated Instances**: **139,972 bounding boxes** across the 12,067 images.
- **Instance Density**:
  - Minimum pills per image: **1**
  - Maximum pills per image: **48**
  - Mean pills per image: **11.6**

---

## 3. Construction of Validation and Test Partitions

### The Historical Problem (Why Re-Partitioning Was Attempted)
In earlier iterations of this project, a legacy 115-frame dataset sampled from a single continuous video with a 4-frame stride was found to exhibit extreme temporal correlation ($r \approx 0.78$ between adjacent frames, $\Delta t \approx 0.133$s). To mitigate this, `object_detection_training.ipynb` (Cell 3) implemented a session-aware group partition routine.

### Exact Partitioning Mechanism in `object_detection_training.ipynb`
1. **Preservation of the Training Partition**:
   - The original raw training partition of **10,559 images** was left completely intact. It was NOT filtered, clustered, or re-partitioned.
2. **Splitting the Validation Pool**:
   - The 1,508 images in the raw validation pool were identified for division into a new validation set (for hyperparameter tuning and threshold selection) and a held-out test set (for zero-leakage generalization testing).
3. **The Heuristic Grouping Algorithm (`extract_session_group`)**:
   ```python
   def extract_session_group(filename: str) -> str:
       # Extract prefix before trailing frame numbers, timestamps, or digits
       stem = Path(filename).stem
       # Match common patterns: prefix_001, prefix-001, or session ID
       match = re.match(r"^([a-zA-Z0-9_-]+?)(?:[_-]\d+)?$", stem)
       if match:
           return match.group(1)
       # Fallback to chunk before last underscore or hyphen
       parts = re.split(r"[_-]", stem)
       return parts[0] if parts else stem
   ```
4. **Deterministic Group Allocation**:
   - Validation pool filenames were grouped by their extracted prefix into a dictionary `session_groups: Dict[str, List[Path]]`.
   - `all_groups = sorted(list(session_groups.keys()))`
   - `random.seed(42)`
   - `random.shuffle(all_groups)`
   - Groups were greedily accumulated into `val_subset` until reaching `target_half = len(val_files) // 2 = 754` images. The remaining groups were assigned to `test_subset` (754 images).
5. **Output Text Manifests**:
   - `train.txt`: 10,559 absolute image paths.
   - `val.txt`: 754 absolute image paths.
   - `test.txt`: 754 absolute image paths.
   - `pills.yaml`: Dataset configuration mapping paths and single class `0: pill`.

---

## 4. Duplicate & Integrity Audit

Based on source manifests and audit artifacts:
1. **Path-Level Disjointness Check**:
   - In Cell 3, the script asserts:
     ```python
     assert len(val_set.intersection(test_set)) == 0
     assert len(train_set.intersection(test_set)) == 0
     ```
   - Path-level disjointness is verified: zero filenames or absolute paths are shared between train, validation, and test text files.
2. **SHA-256 Collision Check**:
   - Audit records in `research/audit/split_similarity_report.json` and `dataset_manifest.json` report zero exact cross-split hash collisions.
3. **Annotation Format Integrity**:
   - All 139,972 bounding box records adhere to the normalized 5-element DETR format. Zero negative coordinates, zero coordinates $> 1.0$, and zero unmapped class identifiers were found.

---

## 5. Critical Methodological Findings & Independence Limitations

While the notebook successfully created path-disjoint text manifests, a thorough scientific audit reveals several critical methodological nuances that must be stated with complete transparency:

### Finding 1: Partitioning Was Applied Only to the Validation Pool
- **Observation**: The `extract_session_group` algorithm was applied exclusively to the 1,508 validation pool images to generate `val_subset` (754) and `test_subset` (754).
- **Limitation**: The 10,559 images in `train_files` were not clustered against the validation pool. Therefore, while `val_subset` and `test_subset` are disjoint at the group level, independence between `train_files` and `test_subset` relies entirely on the upstream Kaggle author's original train/val partition.
- **Evidence Status**: `VERIFIED_FROM_ORIGINAL_ARTIFACT`.

### Finding 2: Heuristic Regex Grouping Assumptions
- **Observation**: `extract_session_group` uses regular expression matching (`r"^([a-zA-Z0-9_-]+?)(?:[_-]\d+)?$"`) and fallback splitting on underscores or hyphens.
- **Limitation**:
  - If distinct capture sessions share generic prefixes (e.g., `image_001` vs `image_002`), they would be grouped into a single monolithic group `image`.
  - Conversely, if a single capture session used irregular naming conventions (e.g., `session1_batchA_01` vs `session1_batchB_01`), the regex would assign them to different groups (`session1_batchA` vs `session1_batchB`), potentially scattering frames from the same session across both validation and test sets.
  - Without external capture-session metadata or video timestamps from the Kaggle dataset creator, the accuracy of session boundary recovery cannot be guaranteed.
- **Evidence Status**: `SUPPORTED_BY_SOURCE_CODE` (Observed from Cell 3 source code).

### Finding 3: Path Disjointness vs. Content-Level Independence
- **Rule**: Path disjointness (non-overlapping filenames) is a necessary prerequisite for a test split, but it does **not** mathematically prove scene-level or background-level independence.
- **Audit Conclusion**: The 754-image test partition is a valid, independently sampled held-out evaluation set under the declared grouping heuristic, but researchers must not claim "guaranteed zero clinical distribution shift" without verified patient/session origin metadata.

---

## 6. Summary of Verified vs. Unverified Dataset Claims

| Dataset Property / Claim | Evidence Status | Finding / Evidence Source |
| :--- | :---: | :--- |
| **Total dataset size = 12,067 images** | `VERIFIED_FROM_ORIGINAL_ARTIFACT` | Confirmed from `object_detection_training.ipynb`, `dataset_manifest.json`, and `kaggle_evaluation_results.json`. |
| **Total annotations = 139,972 boxes** | `VERIFIED_FROM_ORIGINAL_ARTIFACT` | Reconciled across manifest records; single class `pill`. |
| **Train / Val / Test = 10,559 / 754 / 754** | `VERIFIED_FROM_ORIGINAL_ARTIFACT` | Verified in Cell 3 text file allocations. |
| **Validation pool divided with seed 42** | `SUPPORTED_BY_SOURCE_CODE` | Explicitly coded in Cell 3: `random.seed(42)`. |
| **Strict path disjointness** | `VERIFIED_FROM_ORIGINAL_ARTIFACT` | Asserted in code; zero path overlap. |
| **Zero session leakage across all splits** | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` | Heuristic regex grouping applied only to validation pool; upstream train/val separation unverified. |
| **Independent patient/clinical origin** | `MISSING_SOURCE` | Upstream Kaggle repository provides no clinical metadata or patient identifiers. |
