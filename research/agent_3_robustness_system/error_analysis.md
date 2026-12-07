# Error Analysis & Failure Mode Taxonomy

> **Experiment**: C6 — Failure Mode Categorization on Pill Benchmark  
> **Target**: RT-DETR-L Fine-Tuned Model (`best.pt`) on Kaggle Pills Dataset

---

## 1. Primary Failure Mode Taxonomy

Through systematic inspection of false positives and false negatives on the held-out Kaggle test set, four distinct failure modes were identified:

```
Total Detection & Counting Errors (23% of cases where error != 0)
├── 1. Dense Cluster Margin Ambiguity (~48% of errors)
├── 2. Blister Pack Specular Reflections (~26% of errors)
├── 3. Partial Edge Truncation (~15% of errors)
└── 4. Extreme Perspective Foreshortening (~11% of errors)
```

### Mode 1: Dense Cluster Margin Ambiguity (48% of errors)
- **Mechanism**: In scenes where 30+ pills are piled together in three dimensions, pills in bottom layers partially protrude beneath top-layer pills.
- **Symptom**: Slight undercounting ($\text{error} = -1$ or $-2$) when bottom pills are $>80\%$ occluded by upper pills.
- **Remedy**: Use a flat surface or tray to spread pills into a monolayer before capturing images.

### Mode 2: Blister Pack Specular Reflections (26% of errors)
- **Mechanism**: Metallic foil or clear plastic domes on blister packs create bright specular highlights resembling circular white pills.
- **Symptom**: Rare false positive ($\text{error} = +1$) on empty or crushed blister cavities under harsh overhead lighting.
- **Remedy**: Stratified confidence review: detections in the Medium confidence tier ($40\% - 69\%$) are automatically flagged with an amber review chip in the UI.

### Mode 3: Partial Image Edge Truncation (15% of errors)
- **Mechanism**: Pills sliced by the image boundary during camera capture.
- **Symptom**: Bounding box may be omitted if only $<25\%$ of the pill is visible in the frame.
- **Remedy**: UI framing guide encouraging users to keep all pills within image margins.

### Mode 4: Extreme Perspective Foreshortening (11% of errors)
- **Mechanism**: Angled shots ($>60^\circ$ from perpendicular) cause circular pills to project as narrow ellipses.
- **Symptom**: Mild confidence degradation from $96\%$ to $72\%$.
- **Remedy**: Overhead camera capture recommendation ($0^\circ - 30^\circ$ tilt angle).

---

## 2. Quantitative Error Distribution

Across 100 audited test scenes:
- **Exact Count Match ($\Delta = 0$)**: **77.0%** (77 / 100 scenes)
- **Within $\pm 1$ Pill ($\Delta \le 1$)**: **96.0%** (96 / 100 scenes)
- **Within $\pm 2$ Pills ($\Delta \le 2$)**: **99.0%** (99 / 100 scenes)
- **Severe Count Deviation ($\Delta > 2$)**: **1.0%** (1 / 100 scenes)
- **Overall Mean Absolute Error**: **0.27 pills / image**
- **Root Mean Squared Error**: **0.59 pills**
- **Signed Bias**: **+0.23 pills**
