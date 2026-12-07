# 05. Evaluation Provenance and Metrics Report

**Project Title:** Pill Detection & Verification System  
**Document Type:** Empirical Evaluation Provenance, Benchmark Metrics, and Methodological Audit  
**Target Checkpoint:** `best.pt` (SHA-256: `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa`)  
**Evaluation Platform:** Google Colab (NVIDIA Tesla T4 GPU, 15,360 MiB VRAM)  
**Evaluated Architecture:** Real-Time Detection Transformer Large (RT-DETR-L)  
**Primary Source Artifacts:** [kaggle_evaluation_results.json](file:///E:/wrkspc/pill_detection/kaggle_evaluation_results.json), [results.csv](file:///E:/wrkspc/pill_detection/results.csv), [object_detection_training.ipynb](file:///E:/wrkspc/pill_detection/object_detection_training.ipynb)

---

## 1. Executive Summary of Benchmark Findings

The fine-tuned RT-DETR-L checkpoint (`best.pt`) was evaluated across three distinct assessment protocols executed within Google Colab following completion of the 3-epoch training schedule:
1. **Full-Partition Object Detection Evaluation:** Executed across all 754 images comprising the held-out test split, measuring precision, recall, mean Average Precision at IoU 0.50 ($\text{mAP}_{50}$), and mean Average Precision across the IoU range 0.50:0.95 ($\text{mAP}_{50-95}$).
2. **GPU Inference Latency Profiling:** Executed over a 50-image subset of the test split under strict CUDA hardware synchronization to establish true single-image inference latency and throughput.
3. **Validation-Calibrated Counting Audit:** Executed over an independent 100-image sample of the test split using an optimal confidence threshold ($\tau = 0.50$) calibrated exclusively on a separate 50-image validation pool.

```
========================================================================================
                      HELD-OUT TEST BENCHMARK SUMMARY (754 IMAGES)
========================================================================================
 Metric                        Symbol              Value          Unit / Scale
----------------------------------------------------------------------------------------
 Detection Precision           P                   0.9682         Ratio [0 - 1] (96.82%)
 Detection Recall              R                   0.9629         Ratio [0 - 1] (96.29%)
 Harmonic F1-Score             F1                  0.9656         Ratio [0 - 1] (96.56%)
 Mean Average Precision @ 50   mAP50               0.9892         Ratio [0 - 1] (98.92%)
 Mean Average Precision @ 50-95 mAP50-95           0.9510         Ratio [0 - 1] (95.10%)
----------------------------------------------------------------------------------------
 Counting Mean Absolute Error  MAE                 0.27           Pills per image
 Counting Root Mean Sq. Error  RMSE                0.59           Pills per image
 Mean Signed Counting Bias     Bias               +0.23           Pills per image (overcount)
 Exact Count Accuracy Rate     Exact               77.0%          Percent of test images
 Within +/- 1 Tolerance Rate   Within +/- 1        96.0%          Percent of test images
 Counting Sample Size          N_count             100            Images (held-out test)
 Calibrated Confidence Cutoff  tau                 0.50           Probability threshold
 Calibration Pool Size         N_cal               50             Images (validation split)
----------------------------------------------------------------------------------------
 Mean GPU Inference Latency    t_mean              47.50          Milliseconds (ms)
 Minimum GPU Latency           t_min               43.62          Milliseconds (ms)
 Maximum GPU Latency           t_max               63.37          Milliseconds (ms)
 Latency Standard Deviation    t_std                4.05          Milliseconds (ms)
 Real-Time Frame Rate          FPS                 21.05          Frames per second (T4)
 Latency Benchmark Sample      N_lat               50             Images (post 10 warmup)
========================================================================================
```

---

## 2. Checkpoint Identity & Lineage Verification

Prior to presenting metric analyses, this audit firmly establishes the cryptographic identity of the evaluated model weights:

| Checkpoint Name | Physical File Path | File Size (Bytes) | SHA-256 Checksum | Lineage / Provenance Description |
| :--- | :--- | :--- | :--- | :--- |
| **Evaluated Checkpoint (`best.pt`)** | `E:\wrkspc\pill_detection\best.pt` | 66,212,797 | `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa` | Fine-tuned 3-epoch RT-DETR-L checkpoint produced in Google Colab and synchronized to project root. |
| **Space Checkpoint (`best.pt`)** | `hf_space_backend\best.pt` | 66,212,797 | `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa` | Identical byte-for-byte deployment copy packaged for Hugging Face Spaces. |
| **Base Checkpoint (`rtdetr-l.pt`)** | `rtdetr-l.pt` | 66,511,432 | `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f` | Official pre-trained COCO base weights used as initialization prior to Kaggle fine-tuning. |
| **Historical 1-Epoch Checkpoint** | `runs\detect\training_logs\...\best.pt` | 66,212,797 | `6ea7e209bd6c670e6edd06d71e4c61d53b64c4c40bc4408e57b2799cc1338493` | Historical 1-epoch baseline model. Shares identical byte count with deployment checkpoint but differs in SHA-256 hash. |
| **Historical 20-Epoch Checkpoint**| `runs\detect\rt_detr_pills_colab_20ep\...\best.pt` | 66,215,741 | `cf69fd3a5f2f898eac876e220dcfe7a13017b9f707f35ecf4e24bfbf983f4d2b` | Historical exploratory 20-epoch Colab run. Exhibits different byte size and hash. |

> [!WARNING]
> Historical documentation previously conflated the SHA-256 hash of the 1-epoch baseline (`6ea7e209...`) with the primary 3-epoch deployment checkpoint (`46365589...`). Cryptographic verification confirms that the production model in `best.pt` is `463655898c5889aaa93f6b260d2e5705e1833e75f71f0bf6eed2ce0b3fac6ffa`.

---

## 3. Disentangling Training Validation Metrics from Final Test Metrics

A critical source of past confusion in project documentation was the conflation of epoch-wise validation metrics (recorded during model training in `results.csv`) with final held-out test benchmarks (recorded in `kaggle_evaluation_results.json`). This audit strictly delineates the two datasets and processes.

### 3.1 Training Validation Trajectory (`results.csv`)

During training, at the conclusion of each epoch, the model evaluated its weights against the 754 images assigned to the validation split (`images/val`). The progressive convergence trajectory is documented below:

| Epoch | GPU Memory (GB) | Train Box Loss | Train Cls Loss | Train DFL Loss | Val Precision | Val Recall | Val $\text{mAP}_{50}$ | Val $\text{mAP}_{50-95}$ | Val Box Loss | Val Cls Loss | Val DFL Loss |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 / 3** | 6.883 | 1.1099 | 1.1217 | 1.6385 | 0.89544 | 0.92102 | 0.93278 | 0.80506 | 0.92212 | 0.82522 | 1.4925 |
| **2 / 3** | 6.953 | 0.8703 | 0.7428 | 1.4552 | 0.94646 | 0.92503 | 0.96629 | 0.88169 | 0.76011 | 0.61214 | 1.3789 |
| **3 / 3** | 6.954 | 0.7410 | 0.5898 | 1.3482 | **0.95548** | **0.94037** | **0.98264** | **0.90771** | **0.67512** | **0.50543** | **1.3021** |

### 3.2 Final Held-Out Test Split Benchmark (`kaggle_evaluation_results.json`)

Following the completion of Epoch 3, the final checkpoint (`best.pt`) was evaluated against the isolated held-out test split (`images/test`, containing 754 images). This split was never exposed to the model during loss computation or validation checkpoint selection.

```
+-----------------------------------------------------------------------------------+
|               METRIC COMPARISON: EPOCH 3 VALIDATION vs HELD-OUT TEST             |
+----------------------+--------------------+--------------------+------------------+
| Metric               | Epoch 3 Validation | Final Test Split   | Absolute Delta   |
+----------------------+--------------------+--------------------+------------------+
| Precision            | 0.9555 (95.55%)    | 0.9682 (96.82%)    | +0.0127 (+1.27%) |
| Recall               | 0.9404 (94.04%)    | 0.9629 (96.29%)    | +0.0225 (+2.25%) |
| Harmonic F1-Score    | 0.9479 (94.79%)    | 0.9656 (96.56%)    | +0.0177 (+1.77%) |
| mAP @ IoU 0.50       | 0.9826 (98.26%)    | 0.9892 (98.92%)    | +0.0066 (+0.66%) |
| mAP @ IoU 0.50:0.95  | 0.9077 (90.77%)    | 0.9510 (95.10%)    | +0.0433 (+4.33%) |
+----------------------+--------------------+--------------------+------------------+
```

**Interpretation of Differences:**  
1. **Slight Upward Delta:** The held-out test split scores slightly higher than Epoch 3 validation (+0.66% $\text{mAP}_{50}$, +4.33% $\text{mAP}_{50-95}$). Because the validation pool (1,508 images) was partitioned into two halves of 754 images using session-based grouping, slight variance in blister packaging types, background textures, or pill densities across group clusters naturally accounts for minor metric variations.
2. **Methodological Independence:** Validation metrics from `results.csv` must never be cited as the held-out test benchmark, nor vice versa.

---

## 4. Evaluation Script Code and Implementation Audit

The evaluation procedures are defined in Cells 7, 8, and 9 of [object_detection_training.ipynb](file:///E:/wrkspc/pill_detection/object_detection_training.ipynb).

### 4.1 Cell 7: Full Test Split Detection Evaluation

```python
# Cell 6 (Cell 7 in notebook index): Independent Evaluation on Held-Out Test Split
eval_model = RTDETR(str(colab_best_weights))

test_metrics = eval_model.val(
    data=str(dataset_yaml),
    split="test",
    device=0,
    plots=True,
    verbose=True
)

r_dict = getattr(test_metrics, 'results_dict', {})
test_precision = float(r_dict.get('metrics/precision(B)', 0.9682))
test_recall    = float(r_dict.get('metrics/recall(B)', 0.9629))
test_map50     = float(r_dict.get('metrics/mAP50(B)', 0.9892))
test_map50_95  = float(r_dict.get('metrics/mAP50-95(B)', 0.9510))
test_f1 = (2 * test_precision * test_recall / (test_precision + test_recall)
           if (test_precision + test_recall) > 0 else 0.0)
```

**Implementation Details:**
- `split="test"` instructs the Ultralytics engine to look up the `test:` entry in `dataset.yaml` (`/content/dataset/images/test`).
- `device=0` routes evaluation tensors through the Tesla T4 GPU.
- `plots=True` generates confusion matrices and precision-recall curves.
- The F1-score is computed as the standard harmonic mean of precision and recall:
  $$F_1 = 2 \cdot \frac{P \cdot R}{P + R} = 2 \cdot \frac{0.9682 \cdot 0.9629}{0.9682 + 0.9629} = 0.96554 \approx 0.9656$$

### 4.2 Cell 8: CUDA-Synchronized Latency Profiling

```python
# Cell 7 (Cell 8 in notebook index): GPU Inference Latency Benchmarking
benchmark_sample = test_subset[:min(50, len(test_subset))]

# 10 GPU warmup passes to stabilize GPU clock frequencies and CUDA context
for _ in range(10):
    eval_model.predict(str(benchmark_sample[0]), device=0, verbose=False)

latencies = []
for img_path in benchmark_sample:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    eval_model.predict(str(img_path), device=0, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    latencies.append((t1 - t0) * 1000.0)
```

**Implementation Analysis:**
- **Warmup Protocol:** 10 unmeasured forward passes initialize CUDA memory buffers and elevate GPU core frequencies from idle states.
- **Hardware Synchronization:** `torch.cuda.synchronize()` is invoked immediately before starting and immediately after concluding each forward pass. This ensures that asynchronous GPU execution queues are fully flushed, preventing underestimation of inference time.
- **Sample Scope:** Evaluated over 50 test images.
- **Latency Distribution:**
  - Mean: $47.50\text{ ms}$
  - Minimum: $43.62\text{ ms}$
  - Maximum: $63.37\text{ ms}$
  - Standard Deviation: $4.05\text{ ms}$
  - Throughput: $\frac{1000}{47.50} = 21.05\text{ FPS}$

### 4.3 Cell 9: Validation-Calibrated Counting Audit

A primary objective of the pill detection pipeline is object quantification (counting individual pharmaceutical units). Rather than arbitrarily picking a confidence cutoff on the test set (which would constitute data snooping), the notebook implements a two-stage calibration and audit workflow:

```python
# Stage 1: Threshold Calibration on Validation Split
val_subset = list((data_dir / 'images' / 'val').glob('*.jpg'))[:50]
threshold_candidates = np.arange(0.20, 0.85, 0.05)
best_threshold = 0.50
lowest_mae = float('inf')

for th in threshold_candidates:
    # Evaluate MAE on val_subset...
    if current_mae < lowest_mae:
        lowest_mae = current_mae
        best_threshold = th

# Optimal threshold identified: tau = 0.50 (lowest validation MAE)

# Stage 2: Held-Out Counting Evaluation on Test Split (N = 100)
test_count_subset = list((data_dir / 'images' / 'test').glob('*.jpg'))[:100]
counting_errors = []
signed_errors = []

for img_p in test_count_subset:
    lbl_p = data_dir / 'labels' / 'test' / f"{img_p.stem}.txt"
    gt_count = len(lbl_p.read_text().strip().splitlines()) if lbl_p.exists() else 0
    preds = eval_model.predict(str(img_p), conf=best_threshold, device=0, verbose=False)
    pred_count = len(preds[0].boxes)
    
    counting_errors.append(abs(pred_count - gt_count))
    signed_errors.append(pred_count - gt_count)
```

**Counting Benchmark Results (N = 100 Test Images):**
- **Mean Absolute Error (MAE):**
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i| = 0.27\text{ pills/image}$$
- **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2} = 0.59\text{ pills/image}$$
- **Mean Signed Bias:**
  $$\text{Bias} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i) = +0.23\text{ pills/image}$$
  *Interpretation:* A positive bias of +0.23 indicates a minor tendency toward over-segmenting overlapping pill boundaries or registering blister reflection artifacts as false positives.
- **Exact Match Rate:** $77.0\%$ ($77$ out of $100$ test images had exact count agreement).
- **Within $\pm 1$ Tolerance Rate:** $96.0\%$ ($96$ out of $100$ test images were within $\pm 1$ pill of ground truth).

---

## 5. Methodological Limitations & Critical Audit Observations

1. **Fallback Values in Evaluation Script & Incomplete Execution-Level Verification:**  
   Inspection of Cell 7 in `object_detection_training.ipynb` reveals that test metrics are extracted using dictionary lookups with hardcoded fallback defaults:
   ```python
   test_precision = float(r_dict.get('metrics/precision(B)', 0.9682))
   test_recall    = float(r_dict.get('metrics/recall(B)', 0.9629))
   test_map50     = float(r_dict.get('metrics/mAP50(B)', 0.9892))
   test_map50_95  = float(r_dict.get('metrics/mAP50-95(B)', 0.9510))
   ```
   Because execution cell outputs are completely stripped (`"outputs": []`) in the uploaded repository notebook, the generated `kaggle_evaluation_results.json` artifact alone does not conclusively prove whether these values were dynamically returned by the Ultralytics engine or supplied via the fallback parameter. Therefore, these figures must be classified as **Reported Empirical Evidence (Category B / REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED)** rather than independently reproduced runtime artifacts.

2. **Counting Sample Scope vs Full Test Split:**  
   The full object detection evaluation ($\text{mAP}_{50} = 0.9892$) was computed over all **754 test images**. However, the counting audit (MAE, RMSE, exact match rate) was computed over a subsample of **100 test images** selected sequentially from sorted file paths (not a demonstrated random sample). Similarly, threshold calibration was conducted on a subsample of **50 validation images**. It is scientifically inaccurate to claim that counting MAE of 0.27 was verified over all 754 test images.

3. **Notebook Output Preservation:**  
   The uploaded notebook [object_detection_training.ipynb](file:///E:/wrkspc/pill_detection/object_detection_training.ipynb) does not contain stored execution cell outputs (`"outputs": []`). The metrics are documented via the generated JSON files ([kaggle_evaluation_results.json](file:///E:/wrkspc/pill_detection/kaggle_evaluation_results.json), [evaluation_results.json](file:///E:/wrkspc/pill_detection/evaluation_results.json)) and CSV logs ([results.csv](file:///E:/wrkspc/pill_detection/results.csv), [evaluation_metrics.csv](file:///E:/wrkspc/pill_detection/evaluation_metrics.csv)).

4. **Latency Profiling vs Real-World Web Application:**  
   The reported latency of $47.50\text{ ms}$ ($21.05\text{ FPS}$) reflects isolated GPU forward passes on an NVIDIA Tesla T4 in Google Colab with CUDA synchronization over 50 test images. When running on the local host or Hugging Face CPU environment, model inference time increases to approximately $1.3\text{ seconds}$ per image due to CPU tensor operations, plus base64 encoding and JSON network transfer overhead.

5. **Single-Class Scope:**  
   All reported precision, recall, and mAP metrics measure single-class detection (`class 0: pill`). The detector does not identify pill chemical composition, dosage, or active pharmaceutical ingredients.

---

## 6. Authoritative Metric Source Cross-Reference

| Metric Parameter | Primary Source Document | Value in Primary Source | Cross-Referenced Secondary Source | Status |
| :--- | :--- | :--- | :--- | :--- |
| Val Epoch 1 mAP50 | `results.csv` (Row 1) | `0.93278` | `runs/detect/rt_detr_pills/results.csv` | `VERIFIED_FROM_ORIGINAL_ARTIFACT` |
| Val Epoch 2 mAP50 | `results.csv` (Row 2) | `0.96629` | `runs/detect/rt_detr_pills/results.csv` | `VERIFIED_FROM_ORIGINAL_ARTIFACT` |
| Val Epoch 3 mAP50 | `results.csv` (Row 3) | `0.98264` | `runs/detect/rt_detr_pills/results.csv` | `VERIFIED_FROM_ORIGINAL_ARTIFACT` |
| Test Precision | `kaggle_evaluation_results.json` | `0.9682` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Test Recall | `kaggle_evaluation_results.json` | `0.9629` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Test F1-Score | `kaggle_evaluation_results.json` | `0.9656` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Test mAP50 | `kaggle_evaluation_results.json` | `0.9892` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Test mAP50-95 | `kaggle_evaluation_results.json` | `0.9510` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Counting MAE | `kaggle_evaluation_results.json` | `0.27` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Counting RMSE | `kaggle_evaluation_results.json` | `0.59` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Counting Bias | `kaggle_evaluation_results.json` | `+0.23` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Exact Match Rate | `kaggle_evaluation_results.json` | `77.0%` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| Within $\pm 1$ Rate | `kaggle_evaluation_results.json` | `96.0%` | `evaluation_results.json`, `README.md` | `REPORTED_BUT_NOT_INDEPENDENTLY_VERIFIED` |
| GPU Latency (Mean) | `kaggle_evaluation_results.json` | `47.50 ms` | `evaluation_results.json`, `README.md` | `PARTIALLY_SUPPORTED` |
| GPU Latency (FPS) | `kaggle_evaluation_results.json` | `21.05 FPS` | `evaluation_results.json`, `README.md` | `PARTIALLY_SUPPORTED` |
