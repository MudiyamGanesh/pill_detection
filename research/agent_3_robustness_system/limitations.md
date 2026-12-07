# Agent 3 — Robustness & System Limitations

> **Context**: Empirical Limitations of RT-DETR-L on Kaggle Pills Detection Dataset  
> **Updated**: November 2026

---

## 1. Environmental & Domain Limitations

1. **Synthetic vs. Natural Corruptions**:
   - The robustness experiments (C1–C4) evaluate controlled synthetic transformations (brightness scaling, Gaussian blur, additive noise, rectangular occlusion). While mathematically reproducible, synthetic noise does not fully replicate complex natural domain shifts such as dirty lenses, condensation, mixed color temperature lighting, or motion streaks.
2. **Monolayer Assumption**:
   - The counting error model assumes pills are presented in a single physical layer (tabletop, tray, or blister pack). Piled or heaped pills where lower layers are completely obscured cannot be visually resolved by any 2D camera without physical agitation.
3. **Single Visual Class**:
   - The model detects the class `pill`. It does not classify medication type, active pharmaceutical ingredient (API), imprint, or dosage strength.

---

## 2. Hardware & Deployment Scoping

1. **Host CPU vs. Cloud GPU**:
   - CPU inference latency (~1.3 s) is suitable for batch or single-photo web uploads but cannot support real-time 30 FPS video streaming. True real-time video deployment requires a dedicated GPU (e.g. Tesla T4, RTX 3060, or Jetson Orin).
2. **Memory Constraints**:
   - Continuous high-throughput server workloads require ~1.5 GB VRAM per GPU worker and ~1 GB RAM per CPU worker.
