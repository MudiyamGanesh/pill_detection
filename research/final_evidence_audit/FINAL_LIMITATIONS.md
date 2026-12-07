# Final Scientific Limitations & Operational Boundaries

> **Document Type**: Cross-Agent Consolidated Limitations Statement  
> **Project**: Real-Time Detection Transformer (RT-DETR-L) on Kaggle Pills Dataset  
> **Updated**: November 2026

---

## 1. Domain & Algorithmic Scope

1. **Single Visual Class (`pill`)**:
   - The system is an object detector and instance counter. It does not perform chemical identification, pharmaceutical spectrometry, active ingredient analysis, or dosage recognition.
2. **Monolayer Physical Assumption**:
   - Automated counting assumes pills are distributed in a visible monolayer (e.g., blister cavities, counting trays, or unpiled tabletop distributions). Pills completely obscured beneath multiple heaps cannot be resolved in 2D imagery.
3. **Specular Reflections & Clear Capsules**:
   - Clear gelatin capsules or highly reflective foil packaging under direct perpendicular flash can produce localized false positives or lower confidence scores ($40\% - 69\%$), requiring human review.

---

## 2. Hardware & Deployment Scope

1. **Platform Latencies**:
   - Sub-50 ms real-time performance ($21.05$ FPS) is achieved on NVIDIA Tesla T4 Tensor Core GPUs.
   - On standard multi-core CPUs without GPU acceleration, latency is ~1.3 seconds, which is appropriate for asynchronous image upload verification but not continuous 30 FPS video streaming.
2. **Clinical Safety Boundary**:
   - The application is an automated visual decision-support tool. Final pharmaceutical dispensing and patient medication safety must always be verified by licensed healthcare professionals.
