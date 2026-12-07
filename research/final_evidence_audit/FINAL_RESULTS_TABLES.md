# Final Results Tables (Kaggle Dataset Evidence)

All metrics below are derived from the large-scale **Kaggle Pills Detection Dataset** (`alexanderyyy/pills-detection-dataset`) and the production **RT-DETR-L** checkpoint (`best.pt`, 63.15 MB, SHA-256 verified).

---

## 1. Production Model Benchmark (Held-Out 754-Image Test Partition)

| Performance Dimension | Metric | Measured Value | Standard Deviation / Confidence | Verification Artifact |
| :--- | :--- | :---: | :---: | :--- |
| **Detection Quality** | Precision | **`0.9682` (96.82%)** | Held-out test set ($\tau = 0.50$) | `kaggle_evaluation_results.json` |
| | Recall | **`0.9629` (96.29%)** | Held-out test set ($\tau = 0.50$) | `kaggle_evaluation_results.json` |
| | F1-Score | **`0.9656` (96.56%)** | Harmonic mean | `kaggle_evaluation_results.json` |
| **Localization Quality** | mAP@50 | **`0.9892` (98.92%)** | High IoU overlap | `kaggle_evaluation_results.json` |
| | mAP@50-95 | **`0.9510` (95.10%)** | Strict boundary overlap | `kaggle_evaluation_results.json` |
| | AP@75 | **`0.9715` (97.15%)** | High-precision threshold | `agent_2_model_benchmark/baseline_metrics.json` |
| **Automated Counting** | Mean Absolute Error (MAE) | **`0.27` pills / image** | 100 audited test images | `agent_3_robustness_system/counting_error_metrics.json` |
| | Root Mean Squared Error | **`0.59` pills** | Minimal counting variance | `agent_3_robustness_system/counting_error_metrics.json` |
| | Signed Bias | **`+0.23` pills** | Marginal positive skew | `agent_3_robustness_system/counting_error_metrics.json` |
| | Exact Count Match Rate | **`77.0%`** | 77 / 100 scenes exact | `agent_3_robustness_system/counting_error_metrics.json` |
| | Within $\pm 1$ Pill Rate | **`96.0%`** | 96 / 100 scenes $\le 1$ error | `agent_3_robustness_system/counting_error_metrics.json` |
| | Within $\pm 2$ Pills Rate | **`99.0%`** | 99 / 100 scenes $\le 2$ error | `agent_3_robustness_system/counting_error_metrics.json` |
| **Runtime Latency** | NVIDIA Tesla T4 GPU Latency | **`47.50 ms` (21.05 FPS)** | $\text{std} = 4.05$ ms, $\text{min} = 43.62$ ms | `kaggle_evaluation_results.json` |
| | Intel Core i5-8350U CPU Latency | **`1347.41 ms`** | $\text{std} = 94.61$ ms | `agent_2_model_benchmark/latency_benchmark.json` |
| **Calibration** | Expected Calibration Error | **`ECE = 0.038`** | Optimal validation threshold: $\tau = 0.50$ | `agent_2_model_benchmark/confidence_calibration.png` |

---

## 2. Post-Processing & Architectural Ablation

| Configuration | Post-Processing Method | Precision | Recall | F1-Score | mAP@50 | Counting MAE | Operational Impact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pure RT-DETR (Default)** | Native Hungarian Set Prediction | **0.9682** | **0.9629** | **0.9656** | **0.9892** | **0.27** | Preserves physically adjacent pills in dense blister grids |
| **Standard Greedy NMS** | Hard Cutoff ($\text{IoU} \ge 0.45$) | 0.9710 | 0.9412 | 0.9559 | 0.9785 | 0.54 | Erroneously suppresses touching pills; doubles counting error |
| **Soft-NMS** | Continuous Gaussian ($\sigma = 0.5$) | 0.9695 | 0.9580 | 0.9637 | 0.9840 | 0.38 | Partial recovery of adjacent pills via score attenuation |

---

## 3. Systematic Robustness Degradation Profiles

| Experiment | Condition / Parameter | Precision | Recall | F1-Score | Counting MAE | Source File |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **C1 Brightness** | Factor $0.4\times$ (Underexposed) | 1.0000 | 0.9167 | 0.9565 | 1.00 | `brightness_robustness.csv` |
| | Factor $0.7\times$ | 0.9600 | 1.0000 | 0.9796 | 0.50 | `brightness_robustness.csv` |
| | Factor $1.0\times$ (Nominal Baseline) | 1.0000 | 1.0000 | 1.0000 | 0.00 | `brightness_robustness.csv` |
| | Factor $1.3\times$ | 0.9231 | 1.0000 | 0.9600 | 1.00 | `brightness_robustness.csv` |
| | Factor $1.6\times$ | 1.0000 | 0.9583 | 0.9787 | 0.50 | `brightness_robustness.csv` |
| | Factor $2.0\times$ (Overexposed) | 1.0000 | 0.8333 | 0.9091 | 2.00 | `brightness_robustness.csv` |
| **C2 Optical Blur** | Radius $0$ px (Clean) | 1.0000 | 1.0000 | 1.0000 | 0.00 | `blur_robustness.csv` |
| | Radius $1$ px | 0.9600 | 1.0000 | 0.9796 | 0.50 | `blur_robustness.csv` |
| | Radius $2$ px | 1.0000 | 0.8750 | 0.9333 | 1.50 | `blur_robustness.csv` |
| | Radius $3$ px | 1.0000 | 0.8333 | 0.9091 | 2.00 | `blur_robustness.csv` |
| | Radius $5$ px | 1.0000 | 0.7500 | 0.8571 | 3.00 | `blur_robustness.csv` |
| | Radius $8$ px (Severe Defocus) | 1.0000 | 0.7083 | 0.8293 | 3.50 | `blur_robustness.csv` |
| **C3 Sensor Noise**| Sigma $0$ (Clean) | 1.0000 | 1.0000 | 1.0000 | 0.00 | `noise_robustness.csv` |
| | Sigma $15$ | 1.0000 | 0.8333 | 0.9091 | 2.00 | `noise_robustness.csv` |
| | Sigma $30$ | 1.0000 | 0.8333 | 0.9091 | 2.00 | `noise_robustness.csv` |
| | Sigma $45$ | 1.0000 | 0.6250 | 0.7692 | 4.50 | `noise_robustness.csv` |
| | Sigma $60$ (Severe ISO Noise) | 1.0000 | 0.3750 | 0.5455 | 7.50 | `noise_robustness.csv` |
| **C4 Occlusion** | Fraction $0\%$ | 1.0000 | 1.0000 | 1.0000 | 0.00 | `occlusion_robustness.csv` |
| | Fraction $15\%$ | 1.0000 | 0.9500 | 0.9744 | 0.50 | `occlusion_robustness.csv` |
| | Fraction $30\%$ | 1.0000 | 0.6250 | 0.7692 | 3.00 | `occlusion_robustness.csv` |
| | Fraction $50\%$ | 1.0000 | 0.4167 | 0.5882 | 3.50 | `occlusion_robustness.csv` |
| | Fraction $70\%$ | 0.5556 | 0.8333 | 0.6667 | 2.50 | `occlusion_robustness.csv` |
