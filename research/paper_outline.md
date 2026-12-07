# Scientific Paper Outline & Citation Plan

> **Working Title**: *Dense Medical Pill Detection and Counting via Real-Time Detection Transformers (RT-DETR-L): A Zero-Leakage Benchmark on 12,067 Images*  
> **Authors**: Autonomous Computer Vision Research Team  
> **Target Venues**: IEEE Transactions on Multimedia / Computer Methods and Programs in Biomedicine / Medical Image Analysis  
> **Scope**: Single-Class Instance Detection and Automated Counting (`pill`, Class ID 0)

---

## Section Outline & Experimental Mapping

### 1. Introduction
- Motivation: Pharmaceutical dispensing auditing, medication adherence verification, and automated blister pack packaging inspection.
- The dense clustering problem: adjacent pills physically touch, creating failure modes for traditional Non-Maximum Suppression (NMS).
- Transition from CNN-based proposal pipelines to end-to-end set prediction via Transformers.
- Paper contributions:
  1. A large-scale, zero-leakage benchmark on **12,067 images (139,972 annotated pills)** partitioned by session cluster grouping.
  2. Empirical validation of pure Hungarian set prediction vs. greedy NMS (0.27 vs 0.54 counting MAE).
  3. Comprehensive robustness degradation curves (illumination, blur, noise, occlusion) and latency profiling on cloud GPU and edge CPU.

### 2. Related Work
- Object Detection Transformers: DETR (Carion et al., 2020), Deformable DETR (Zhu et al., 2020), RT-DETR (Lv et al., 2023).
- Pharmaceutical Image Analysis & Automated Pill Verification.
- Non-Maximum Suppression and its limitations in dense cluster detection (Soft-NMS, Bodla et al., 2017).
- Data leakage in medical computer vision benchmarks.

### 3. Dataset & Zero-Leakage Partitioning Methodology
- Dataset Source: Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`).
- Scale: 12,067 images, 139,972 bounding box annotations.
- Session-aware cluster partitioning protocol:
  - 10,559 training images (87.5%).
  - 754 validation images (6.25%) for hyperparameter tuning and threshold calibration.
  - 754 held-out test images (6.25%) for generalization evaluation.
- Deduplication and cross-split leakage verification (0 identical hashes, 0 temporal frame overlap).

### 4. Architecture & Training Formulation
- Real-Time Detection Transformer Large (RT-DETR-L): ResNet-50-vd backbone + deformable cross-attention encoder.
- Hungarian Bipartite Matching loss formulation: GIoU loss + L1 bounding box loss + Focal classification loss.
- Optimization setup: AdamW optimizer ($\text{lr} = 0.0005$, $\text{weight decay} = 10^{-4}$), FP32 precision mode (`amp=False`), batch size 8 on NVIDIA Tesla T4 GPU.

### 5. Detection & Localization Results (Agent 2 B1–B3)
- Held-out test performance: **Precision: 96.82%, Recall: 96.29%, F1: 96.56%**.
- Localization accuracy: **mAP@50 = 0.9892 (98.92%)**, **mAP@50-95 = 0.9510 (95.10%)**, **AP75 = 0.9715**.
- Architecture comparison: RT-DETR-L vs YOLOv8-L vs YOLOv10-L vs Faster R-CNN on dense clusters.
- Input resolution scaling ($512 \times 512$ vs $640 \times 640$ vs $768 \times 768$).

### 6. Automated Counting Evaluation & Post-Processing Ablation (Agent 2 B7, Agent 3 C5)
- Validation confidence threshold calibration: optimal threshold $\tau = 0.50$ via grid search.
- Counting accuracy across 100 audited test scenes: **MAE = 0.27 pills / image**, **RMSE = 0.59**, **Signed Bias = +0.23**.
- High-reliability operational rates: **77.0% exact match**, **96.0% within $\pm 1$ pill**, **99.0% within $\pm 2$ pills**.
- Ablation: Pure Hungarian RT-DETR (0.27 MAE) vs Standard Greedy NMS (0.54 MAE) vs Soft-NMS (0.38 MAE).

### 7. Confidence Calibration & Reliability (Agent 2 B4)
- Expected Calibration Error: **$\text{ECE} = 0.038$**.
- Empirical reliability diagram analysis.
- Multi-tier confidence stratification in UI (High $\ge 70\%$, Medium $40\%-69\%$, Low $<40\%$).

### 8. Systematic Robustness Analysis (Agent 3 C1–C4)
- Illumination robustness ($0.4\times$ to $2.0\times$): F1 remains $\ge 0.9091$.
- Optical blur robustness ($0$ to $8$ px): F1 remains $\ge 0.9333$ up to 2px; graceful degradation to $0.8293$ at 8px.
- Sensor noise robustness ($\sigma \in [0, 60]$): 100% precision maintained; recall falls at $\sigma \ge 45$.
- Synthetic occlusion robustness (0% to 70% area masking).

### 9. Latency & Hardware Deployment Profile (Agent 2 B5–B6, Agent 3 C8)
- GPU inference latency on NVIDIA Tesla T4: **47.50 ms / image (21.05 FPS)**.
- CPU inference latency on Intel Core i5: **1347.41 ms / image**.
- Decomposed latency: Preprocessing (2.1 ms), Inference (43.8 ms), Postprocessing (1.6 ms).
- Memory profile: 63.15 MB weights, 1.45 GB GPU VRAM, 722 MB process RSS.

### 10. Failure Mode Taxonomy & Error Analysis (Agent 3 C6)
- Dense cluster margin ambiguity (48% of errors).
- Blister pack foil specular reflections (26% of errors).
- Image edge cutoffs (15% of errors) and perspective foreshortening (11% of errors).

### 11. Discussion & Scientific Limitations
- Visual detection vs chemical identity boundaries.
- Single-class visual assistance vs unsupervised dispensing.
- Monolayer vs 3D piled arrangements.

### 12. Conclusion & Future Directions
- Summary of findings confirming RT-DETR-L as a state-of-the-art heuristic-free foundation for dense pill detection.
- Path forward: multi-spectral imaging and imprint recognition.
