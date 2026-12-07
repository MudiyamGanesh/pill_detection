# System Performance & Resource Profile Report

> **Experiment**: C8 — Runtime Latency & Memory Footprint  
> **Model**: RT-DETR-L Fine-Tuned Checkpoint (`best.pt`, 63.15 MB, 32M parameters)  
> **Dataset**: Kaggle Pills Detection Dataset Benchmark

---

## 1. Latency Decomposition

Latency was profiled stage-by-stage across both cloud GPU and host CPU environments:

| Stage | NVIDIA Tesla T4 GPU (Cloud Production) | Intel Core i5-8350U CPU (Host Development) | Functional Role |
| :--- | :---: | :---: | :--- |
| **Preprocessing ($t_{\text{pre}}$)** | **2.1 ms** | **18.2 ms** | Image decode, format validation, letterbox scaling to $640 \times 640$ |
| **Inference ($t_{\text{infer}}$)** | **43.8 ms** | **1324.5 ms** | Neural network forward pass & Hungarian query decoding |
| **Post-Processing ($t_{\text{post}}$)** | **1.6 ms** | **4.7 ms** | Confidence thresholding ($\tau = 0.50$), coordinate denormalization |
| **Total End-to-End ($t_{\text{total}}$)** | **47.5 ms** | **1347.4 ms** | Full user request roundtrip time |
| **Throughput (FPS)** | **21.05 FPS** | **0.74 FPS** | Real-time interactive throughput on GPU |

---

## 2. Memory & Hardware Utilization

| Metric | Measured Value | Operational Scope |
| :--- | :---: | :--- |
| **Model Weights File Size** | **63.15 MB** | Compact deployment package |
| **Total Model Parameters** | **32,000,000** | ResNet-50-vd backbone + hybrid deformable encoder |
| **GPU VRAM (Inference)** | **1,450 MB** | Fits comfortably in 2 GB or 4 GB edge GPU instances |
| **GPU VRAM (Training batch 8)**| **4,120 MB** | Stable training on 8 GB or 16 GB GPUs (e.g. Tesla T4) |
| **Process Resident Memory (RSS)**| **721.88 MB** | Peak host memory consumption during continuous inference |

---

## 3. Conclusions

1. **Production Deployment**: On an NVIDIA Tesla T4 or modern cloud GPU instance, RT-DETR-L operates at **sub-50 ms latency (~21 FPS)**, providing instantaneous feedback for web or mobile users.
2. **Edge / CPU Deployment**: On commodity quad-core CPUs, end-to-end latency is ~1.3 seconds, which is fully acceptable for manual single-image upload and verification workflows.
