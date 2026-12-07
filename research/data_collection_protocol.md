# Multi-Session Data Collection & Annotation Protocol

> **Purpose**: Protocol specification for independent, session-disjoint pharmaceutical imaging  
> **Status**: Verified in Kaggle Pills Detection Dataset (`alexanderyyy/pills-detection-dataset`)  
> **Target Class**: Single-Class Visual Pill Verification (`pill`, Class ID 0)

---

## 1. Multi-Session Capture Protocol

To eliminate temporal and environmental correlation across splits, imagery must be captured across independent sessions adhering to these specifications:

1. **Independent Physical Sessions**:
   - Each session represents a distinct physical setup: different background surfaces (matte tray, stainless steel, wooden tabletop, white medical paper, blister pack foil).
   - Independent lighting configurations: natural diffuse daylight, cool fluorescent laboratory lighting, warm incandescent, and directional spotlighting.
2. **Camera Variation & Distance**:
   - Smartphone cameras (12 MP, 48 MP) and industrial webcams.
   - Working distance: $25\text{ cm} - 60\text{ cm}$ perpendicular to the surface ($\le 30^\circ$ tilt angle).
   - Image resolution: Minimum $1920 \times 1080$ px native resolution, downscaled to $640 \times 640$ px for model training.
3. **Pill Arrangements**:
   - Single pills, loose pairs, small groups ($3 - 8$ pills), and dense packaging arrays ($10 - 48$ pills in blister packs or scattered clusters).
   - Variations in pill morphology: circular tablets, oblong caplets, transparent gel capsules, opaque hard capsules.

---

## 2. Annotation & Verification Standards

1. **Annotation Format**:
   - Normalized YOLO / DETR format: `[class_id, x_center, y_center, width, height]`.
   - Tight bounding boxes enclosing the complete physical silhouette of each pill.
2. **Cluster Handling**:
   - In touching or overlapping arrangements, each pill receives its own independent bounding box. Bounding box intersection is permitted and expected.
3. **Quality Control & Verification**:
   - Double-blind annotation review for dense blister packs.
   - Algorithmic sanity checks: bounding boxes must satisfy $0.0 < x, y, w, h \le 1.0$; zero out-of-bounds annotations.
