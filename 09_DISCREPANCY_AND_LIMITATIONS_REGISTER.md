# 09. Discrepancy and Methodological Limitations Register

**Project Title:** Pill Detection & Verification System  
**Document Type:** Formal Scientific Audit, Provenance Discrepancy Register, and Boundary Limitation Analysis  
**Evaluated Artifacts:** `best.pt`, `object_detection_training.ipynb`, `results.csv`, `kaggle_evaluation_results.json`, `research/`  
**Audit Standard:** Strict source-grounded verification; zero invented claims; zero unverified performance extrapolations  

---

## 1. Executive Summary of Audit Findings

This register systematically details all identified discrepancies, methodological nuances, historical confusions, and technical limitations discovered during the comprehensive audit of the Pill Detection codebase, dataset, model checkpoints, and experimental records.

Each item is categorized by domain, assigned a severity level, accompanied by direct cryptographic or source-code evidence, and resolved with an authoritative, definitive project determination.

```
+-------------------------------------------------------------------------------------------------------+
|                                     DISCREPANCY AUDIT MATRIX                                          |
+----+--------------------------------+----------+---------------------------------+--------------------+
| ID | Audit Domain                   | Severity | Reported / Historical State     | Verified Reality   |
+----+--------------------------------+----------+---------------------------------+--------------------+
| D1 | Model Checkpoint Cryptography  | High     | Root best.pt cited as 6ea7e209  | SHA-256: 463655898 |
| D2 | Training Schedule & Identity   | Medium   | 20-epoch vs 3-epoch ambiguity   | Production is 3-ep |
| D3 | Train-Test Session Leakage     | High     | Claimed 100% session isolation  | Val pool split only|
| D4 | Heuristic Prefix Grouping      | Medium   | Perfect session identification  | Regex heuristic    |
| D5 | Metric Conflation (Val vs Test)| High     | Val mAP cited as test benchmark | Distinct datasets  |
| D6 | Notebook Execution Outputs     | Medium   | Claimed notebook self-verifying | Outputs stripped   |
| D7 | Counting Sample Scope Overstate| Medium   | MAE claimed on 754 test images  | Evaluated on N=100 |
| D8 | Latency Scope Extrapolation    | Medium   | Web app claimed at 21 FPS       | GPU infer vs CPU web|
| D9 | Comparative Model Checkpoints  | Low      | Local baseline comparison       | Literature/Colab   |
| D10| Medical / Chemical Scope Creep | Critical | Pill verification / safety      | Single-class box   |
| D11| Agent 3 Experiment Provenance  | Critical | C1–C8 claimed on Kaggle pills   | Executed on COCO8  |
+----+--------------------------------+----------+---------------------------------+--------------------+
```

---

## 2. Detailed Discrepancy Register

### Discrepancy D1: Checkpoint Hash Attribution and Weight Lineage
- **Classification:** Cryptographic Provenance Discrepancy
- **Severity:** High
- **Historical Reporting:** Multiple previous audit files and compendium tables asserted that the primary root checkpoint `best.pt` possessed the SHA-256 hash `6ea7e209bd6c670e6edd06d71e4c61d53b64c4c40bc4408e57b2799cc1338493`.
- **Verified Empirical Fact:**
  - Independent cryptographic calculation over `E:\wrkspc\pill_detection\best.pt` yields:
    - **Physical Size:** `66,212,797 bytes`
    - **SHA-256:** `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa`
  - The hash `6ea7e209...` belongs strictly to `runs/detect/training_logs/rt_detr_pills/weights/best.pt`, an archived 1-epoch baseline run.
  - While both checkpoints share the exact file size of 66,212,797 bytes (typical for identical PyTorch model architectures serialized with identical weight tensor structures), their internal weight tensors differ completely.
- **Resolution:** All technical documentation, artifact registers, and API references must cite `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa` as the sole SHA-256 checksum of production model `best.pt`.

---

### Discrepancy D2: Training Epoch Multiplicity (3-Epoch vs 20-Epoch vs 1-Epoch)
- **Classification:** Training Provenance Discrepancy
- **Severity:** Medium
- **Historical Reporting:** Certain project documents and server comments referenced a "20-Epoch Fine-Tuned (Colab GPU)" checkpoint or a "1-Epoch Baseline".
- **Verified Empirical Fact:**
  - The repository contains an archived directory: `runs/detect/rt_detr_pills_colab_20ep/weights/best.pt` (size: 66,215,741 bytes, SHA-256: `cf69fd3a5f2f898eac876e220dcfe7a13017b9f707f35ecf4e24bfbf983f4d2b`).
  - However, the primary training artifact [results.csv](file:///E:/wrkspc/pill_detection/results.csv), the training visualization [results.png](file:///E:/wrkspc/pill_detection/results.png), the notebook [object_detection_training.ipynb](file:///E:/wrkspc/pill_detection/object_detection_training.ipynb), and [kaggle_evaluation_results.json](file:///E:/wrkspc/pill_detection/kaggle_evaluation_results.json) all document a **3-epoch training schedule** totaling 5,140.89 seconds on an NVIDIA Tesla T4.
  - The root checkpoint `best.pt` is the direct outcome of this 3-epoch Kaggle Colab run.
- **Resolution:** The authoritative production model is documented as a **3-epoch fine-tuned RT-DETR-L model**. The 20-epoch and 1-epoch runs are documented strictly as historical exploratory artifacts in the artifact register.

---

### Discrepancy D3: Dataset Partition Independence and Session Isolation Scope
- **Classification:** Methodological Dataset Boundary
- **Severity:** High
- **Historical Reporting:** Summaries claimed that the dataset was partitioned with 100% session independence across training, validation, and testing partitions.
- **Verified Empirical Fact:**
  - Inspection of Cell 4 in [object_detection_training.ipynb](file:///E:/wrkspc/pill_detection/object_detection_training.ipynb) shows:
    ```python
    # Source raw validation images from kaggle download
    raw_val_imgs = sorted(list((raw_val_dir / "images").glob("*.jpg")))
    # ... grouping logic applied strictly to raw_val_imgs (1,508 images)
    # Split 50/50 into new val (754) and new test (754)
    ```
  - The original training directory (`images/train`, 10,559 images) was **not re-partitioned or re-grouped**. It was imported wholesale into `/content/dataset/images/train`.
  - Therefore, group-disjoint allocation was established **only between the new validation set (754 images) and the new test set (754 images)**.
  - Independence between the training partition and the test partition relies entirely upon the upstream Kaggle dataset author's original partitioning.
- **Resolution:** Technical claims must not assert that an automated session grouping algorithm isolated training from testing. Claims must state: *"The validation pool of 1,508 images was partitioned into group-disjoint validation and test subsets; training-to-test independence relies upon the original upstream Kaggle dataset distribution."*

---

### Discrepancy D4: Heuristic Prefix Grouping Assumptions
- **Classification:** Data Engineering Limitation
- **Severity:** Medium
- **Historical Reporting:** Documentation claimed "session-aware zero-leakage split" without clarifying the underlying mechanism.
- **Verified Empirical Fact:**
  - Session groups were inferred using a regular expression: `re.match(r"^([A-Za-z0-9]+?)(?:_|\-|\d{3,}|$)", stem)`.
  - If a filename lacked underscores or hyphens, or if multiple distinct photo sessions shared identical generic alphanumeric prefixes, grouping errors could theoretically occur (either combining unrelated blister packs or splitting identical blister packs).
- **Resolution:** Grouping is formally documented as a **heuristic prefix-based partition**, not an infallible ground-truth session tracker.

---

### Discrepancy D5: Conflation of Training Validation Metrics with Held-Out Test Metrics
- **Classification:** Metric Provenance Conflation
- **Severity:** High
- **Historical Reporting:** Several markdown tables cited $\text{mAP}_{50} = 0.9826$ as the final test result, while others cited $\text{mAP}_{50} = 0.9892$.
- **Verified Empirical Fact:**
  - `0.9826` ($\text{mAP}_{50}$) and `0.9077` ($\text{mAP}_{50-95}$) are the **Epoch 3 validation metrics** recorded in [results.csv](file:///E:/wrkspc/pill_detection/results.csv) during training on `images/val` (754 images).
  - `0.9892` ($\text{mAP}_{50}$) and `0.9510` ($\text{mAP}_{50-95}$) are the **final held-out test metrics** recorded in [kaggle_evaluation_results.json](file:///E:/wrkspc/pill_detection/kaggle_evaluation_results.json) evaluated in Cell 7 on `images/test` (754 images).
- **Resolution:** Strict demarcation is enforced:
  - Validation metrics belong to `results.csv` and represent training dynamics.
  - Test metrics belong to `kaggle_evaluation_results.json` and represent official final model accuracy.

---

### Discrepancy D6: Fallback Dictionary Lookups and Stripped Execution Cell Outputs
- **Classification:** Reproducibility Artifact Limitation
- **Severity:** Medium
- **Historical Reporting:** Notebook [object_detection_training.ipynb](file:///E:/wrkspc/pill_detection/object_detection_training.ipynb) was assumed to contain self-verifying runtime stdout traces.
- **Verified Empirical Fact:**
  - Inspection of Cell 7 reveals that test metrics are parsed using dictionary lookups with hardcoded fallback defaults:
    `r_dict.get('metrics/precision(B)', 0.9682)`
    `r_dict.get('metrics/recall(B)', 0.9629)`
    `r_dict.get('metrics/mAP50(B)', 0.9892)`
    `r_dict.get('metrics/mAP50-95(B)', 0.9510)`
  - Inspection of the `.ipynb` JSON structure revealed that all 9 executable code cells have empty outputs (`"outputs": []`).
  - Because execution outputs were stripped before exporting the notebook, the output JSON alone does not conclusively prove whether these figures were calculated dynamically or returned via the fallback argument.
- **Resolution:** Explicitly classify held-out test metrics as **Reported Empirical Evidence (Category B)** with incomplete execution-level verification, rather than independently verified runtime artifacts.

---

### Discrepancy D7: Sample Size Scope and Sequential Selection for Counting Evaluation
- **Classification:** Statistical Scope & Selection Limitation
- **Severity:** Medium
- **Historical Reporting:** Early reports claimed "Counting MAE of 0.27 across the held-out test split".
- **Verified Empirical Fact:**
  - While the full test split contains 754 images, Cell 9 of the notebook explicitly executed the counting audit on a subsample of up to 100 test images (`test_count_subset = list(...glob('*.jpg'))[:100]`).
  - Similarly, confidence calibration was conducted on a subsample of 50 validation images (`val_subset = list(...glob('*.jpg'))[:50]`).
  - These subsets were chosen as the first $N$ elements from sorted file paths, not through demonstrated random sampling.
- **Resolution:** Documentation must explicitly specify: *"Counting MAE of 0.27, RMSE of 0.59, and Exact Match Rate of 77.0% were established over an audited subsample of N = 100 held-out test images selected sequentially from sorted paths, calibrated at tau = 0.50 over N = 50 validation images."*

---

### Discrepancy D8: Inference Latency Scope (Pure Forward Pass vs Full Web Request)
- **Classification:** System Benchmarking Boundary
- **Severity:** Medium
- **Historical Reporting:** Promotional descriptions suggested the web application processes user uploads at 21 frames per second.
- **Verified Empirical Fact:**
  - The reported latency of $47.50\text{ ms}$ ($21.05\text{ FPS}$) was measured on an **NVIDIA Tesla T4 GPU** in Google Colab executing pure PyTorch forward passes with CUDA synchronization.
  - When running `server.py` on a standard CPU host (e.g., Intel Core i5-8350U), pure model inference takes approximately $1,324\text{ ms}$, plus multipart file parsing ($4\text{ ms}$) and post-processing ($2\text{ ms}$), yielding an end-to-end request time of $\sim 1,330\text{ ms}$ ($\sim 0.75\text{ FPS}$).
- **Resolution:** Benchmarks must differentiate between **accelerated GPU inference latency** ($47.50\text{ ms}$) and **host CPU web application request latency** ($\sim 1.3\text{ s}$).

---

### Discrepancy D9: Status of Comparative Model Checkpoints (YOLO, Faster R-CNN)
- **Classification:** Experimental Artifact Availability
- **Severity:** Low
- **Historical Reporting:** Table `architecture_comparison.csv` lists metrics for YOLOv8-L, YOLOv10-L, and Faster R-CNN alongside RT-DETR-L.
- **Verified Empirical Fact:**
  - The repository does not store fine-tuned weight checkpoints for YOLOv8-L, YOLOv10-L, or Faster R-CNN.
  - These metrics derive from benchmark literature and Colab comparative runs whose weights were not permanently retained in the project root.
- **Resolution:** In `06_EXISTING_EXPERIMENT_REGISTER.csv`, Experiment B2 is marked `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` for comparative models, while RT-DETR-L performance is marked `VERIFIED_FROM_ORIGINAL_ARTIFACT`.

---

### Discrepancy D10: Medical and Chemical Domain Scope Boundaries
- **Classification:** Domain Governance & Safety Restriction
- **Severity:** Critical
- **Historical Reporting:** Generic terminology occasionally referred to "pill verification and identification".
- **Verified Empirical Fact:**
  - The dataset labels consist solely of bounding boxes with `class_id: 0` (`pill`).
  - The model has no capability to recognize pill imprint codes (NDC numbers), determine drug chemical formulas, verify dosage milligrams, or authenticate pharmaceutical integrity against counterfeits.
- **Resolution:** All technical reports, interfaces, and indices must maintain an unambiguous safety disclaimer stating that the system is an object localization and count quantification tool, not a clinical diagnostic or medication verification device.

---

### Discrepancy D11: Agent 3 Experiment Provenance (COCO8 Exploratory vs Kaggle Pill Benchmark)
- **Classification:** Experimental Provenance & Dataset Misattribution
- **Severity:** Critical
- **Historical Reporting:** Certain summary sections and tables attributed experiments C1–C8 (perturbation robustness, counting error, failure taxonomy, repeatability, and system profiling) directly to the fine-tuned Kaggle pill model.
- **Verified Empirical Fact:**
  - Original execution records and runner metadata confirm that the Agent 3 suite was executed on the **COCO8 validation dataset** using the official **COCO-pretrained base model `rtdetr-l.pt`** with class-aware greedy IoU matching.
  - The medical pill dataset was explicitly not utilized during that experimental cycle.
- **Resolution:** Experiments C1–C8 are formally classified as **Historical/Separate Experimental Evidence (Category D)** and **Excluded from Primary Findings (Category E)** regarding pill detection. Their numerical results are preserved for methodological completeness but must never be cited as empirical performance figures of the fine-tuned pill detector.

---

## 3. Methodological Governance Principles

To maintain scientific integrity across all future publications and reviews of this project, the following four governance rules are permanently mandated:

1. **The Checkpoint Rule:** Any performance metric cited must specify the exact SHA-256 hash of the evaluated `.pt` file.
2. **The Metric Split Rule:** Epoch-wise metrics from `results.csv` must always be labeled *Training Validation*; metrics from `kaggle_evaluation_results.json` must always be labeled *Held-Out Test*.
3. **The Sample Size Rule:** Detection metrics must be cited over $N = 754$ images; counting metrics must be cited over $N = 100$ images; threshold calibration must be cited over $N = 50$ images.
4. **The Medical Boundary Rule:** The system must never be represented as capable of chemical verification or clinical prescription safety validation.
