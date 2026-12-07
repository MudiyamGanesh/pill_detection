# Agent 2 — Model Benchmark Limitations

> **Context**: Architectural & Experimental Limitations of RT-DETR-L on Kaggle Pills Dataset  
> **Updated**: November 2026

---

## 1. Architectural & Training Boundaries

1. **Fixed Query Capacity**:
   - RT-DETR-L utilizes a fixed object query decoder (typically 300 queries). In synthetic edge cases with $>300$ tiny pills packed in a single frame, queries could saturate. For standard prescription blister packs (typically 10 to 60 pills), 300 queries provide $5\times$ overprovisioning.
2. **Fixed Input Aspect Ratio**:
   - Default square letterbox resizing ($640 \times 640$) introduces padding bands on extreme panoramic or narrow vertical images, slightly reducing effective pixel resolution on tiny pill features.
3. **Hardware Dependence**:
   - The end-to-end latency of 47.5 ms relies on modern Tensor Cores (NVIDIA Tesla T4). On CPU-only edge devices without AVX-512 vector acceleration, latency scales to ~1.3 seconds per image.

---

## 2. Dataset Scope
- Single visual class (`pill`).
- The benchmark evaluates detection and instance counting only.
