"""
Agent 3 — Robustness and System Evaluation (C1–C8)
Non-medical benchmark: Ultralytics COCO8 + COCO-pretrained RT-DETR-L (rtdetr-l.pt).
Does not modify application code, architecture, or checkpoint weights.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from ultralytics import RTDETR
from ultralytics.utils.downloads import safe_download
import ultralytics

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SHARED = ROOT / "research" / "shared"
SEED = 42
CONF = 0.25
IOU_MATCH = 0.50
IMGSZ = 640
DEVICE = "cpu"
WEIGHTS = ROOT / "rtdetr-l.pt"
COCO8_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip"
DATA_DIR = OUT / "_coco8_cache"
TRANSFORM_DIR = OUT / "_synthetic_transforms"
np.random.seed(SEED)
torch.manual_seed(SEED)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def env_info() -> dict:
    mem = psutil.virtual_memory()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": DEVICE,
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "cpu_count": psutil.cpu_count(logical=True),
        "weights": str(WEIGHTS),
        "conf_threshold": CONF,
        "imgsz": IMGSZ,
        "seed": SEED,
        "timestamp_utc": utc_now(),
    }


def ensure_coco8() -> Path:
    """Download COCO8 if needed; return dataset root containing images/ and labels/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    marker = DATA_DIR / "coco8" / "images" / "val"
    if marker.exists() and any(marker.glob("*.jpg")):
        return DATA_DIR / "coco8"
    zip_path = DATA_DIR / "coco8.zip"
    if not zip_path.exists():
        print(f"Downloading COCO8 to {zip_path}...")
        safe_download(COCO8_URL, dir=str(DATA_DIR), unzip=True, delete=False)
    # Ultralytics may extract to DATA_DIR/coco8
    if not (DATA_DIR / "coco8").exists():
        # try find extracted folder
        for p in DATA_DIR.iterdir():
            if p.is_dir() and (p / "images").exists():
                return p
        raise FileNotFoundError("COCO8 extract failed")
    return DATA_DIR / "coco8"


def write_coco8_yaml(coco8_root: Path) -> Path:
    yml = OUT / "coco8_agent3.yaml"
    # COCO80 class names abbreviated via ultralytics default if possible
    text = f"""# Agent-3 temporary COCO8 config (non-medical)
path: {coco8_root.as_posix()}
train: images/train
val: images/val
test: images/val
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
  8: boat
  9: traffic light
  10: fire hydrant
  11: stop sign
  12: parking meter
  13: bench
  14: bird
  15: cat
  16: dog
  17: horse
  18: sheep
  19: cow
  20: elephant
  21: bear
  22: zebra
  23: giraffe
  24: backpack
  25: umbrella
  26: handbag
  27: tie
  28: suitcase
  29: frisbee
  30: skis
  31: snowboard
  32: sports ball
  33: kite
  34: baseball bat
  35: baseball glove
  36: skateboard
  37: surfboard
  38: tennis racket
  39: bottle
  40: wine glass
  41: cup
  42: fork
  43: knife
  44: spoon
  45: bowl
  46: banana
  47: apple
  48: sandwich
  49: orange
  50: broccoli
  51: carrot
  52: hot dog
  53: pizza
  54: donut
  55: cake
  56: chair
  57: couch
  58: potted plant
  59: bed
  60: dining table
  61: toilet
  62: tv
  63: laptop
  64: mouse
  65: remote
  66: keyboard
  67: cell phone
  68: microwave
  69: oven
  70: toaster
  71: sink
  72: refrigerator
  73: book
  74: clock
  75: vase
  76: scissors
  77: teddy bear
  78: hair drier
  79: toothbrush
nc: 80
"""
    yml.write_text(text, encoding="utf-8")
    return yml


def list_val_images(coco8_root: Path) -> list[Path]:
    d = coco8_root / "images" / "val"
    imgs = sorted(list(d.glob("*.jpg")) + list(d.glob("*.png")))
    return imgs


def load_yolo_labels(label_path: Path, w: int, h: int) -> list[dict]:
    """YOLO txt -> absolute xyxy + class."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        boxes.append({"cls": cls, "xyxy": [x1, y1, x2, y2]})
    return boxes


def label_path_for(img: Path, coco8_root: Path) -> Path:
    # images/val/x.jpg -> labels/val/x.txt
    rel = img.relative_to(coco8_root / "images")
    return coco8_root / "labels" / rel.with_suffix(".txt")


def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_detections(gt: list[dict], pred: list[dict], iou_thr: float = IOU_MATCH):
    """Greedy class-aware matching. Returns tp, fp, fn, pairs."""
    matched_gt = set()
    matched_pred = set()
    pairs = []
    # sort preds by conf desc
    order = sorted(range(len(pred)), key=lambda i: pred[i]["conf"], reverse=True)
    for pi in order:
        p = pred[pi]
        best_j, best_iou = -1, 0.0
        for j, g in enumerate(gt):
            if j in matched_gt:
                continue
            if g["cls"] != p["cls"]:
                continue
            iou = box_iou(p["xyxy"], g["xyxy"])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thr:
            matched_gt.add(best_j)
            matched_pred.add(pi)
            pairs.append((best_j, pi, best_iou))
    tp = len(matched_gt)
    fp = len(pred) - len(matched_pred)
    fn = len(gt) - len(matched_gt)
    return tp, fp, fn, pairs, matched_gt, matched_pred


def predict_boxes(model, img_input, conf: float = CONF) -> list[dict]:
    results = model.predict(
        img_input, conf=conf, imgsz=IMGSZ, device=DEVICE, verbose=False
    )
    out = []
    if not results:
        return out
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return out
    for b in r.boxes:
        out.append(
            {
                "cls": int(b.cls[0].item()),
                "conf": float(b.conf[0].item()),
                "xyxy": [float(x) for x in b.xyxy[0].tolist()],
            }
        )
    return out


def metrics_from_counts(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pred_count": tp + fp,
        "gt_count": tp + fn,
    }


def evaluate_image_list(model, items: list[tuple[Path, list[dict]]], conf=CONF) -> dict:
    """items: list of (image_path_or_pil_path, gt_boxes)."""
    tot_tp = tot_fp = tot_fn = 0
    count_errs = []
    per_image = []
    latencies = []
    for img_path, gt in items:
        t0 = time.perf_counter()
        preds = predict_boxes(model, str(img_path) if not isinstance(img_path, Image.Image) else img_path, conf=conf)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        tp, fp, fn, pairs, _, _ = match_detections(gt, preds)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        gt_n, pr_n = len(gt), len(preds)
        count_errs.append(pr_n - gt_n)
        per_image.append(
            {
                "image": str(img_path) if not isinstance(img_path, Image.Image) else "PIL",
                "gt": gt_n,
                "pred": pr_n,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "count_error": pr_n - gt_n,
            }
        )
    m = metrics_from_counts(tot_tp, tot_fp, tot_fn)
    m["mean_latency_ms"] = round(float(np.mean(latencies)) if latencies else 0.0, 2)
    m["per_image"] = per_image
    m["count_errors"] = count_errs
    if count_errs:
        m["count_mae"] = round(float(np.mean(np.abs(count_errs))), 4)
        m["count_rmse"] = round(float(np.sqrt(np.mean(np.square(count_errs)))), 4)
    else:
        m["count_mae"] = None
        m["count_rmse"] = None
    return m


def load_clean_items(coco8_root: Path) -> list[tuple[Path, list[dict]]]:
    items = []
    for img in list_val_images(coco8_root):
        with Image.open(img) as im:
            w, h = im.size
        gt = load_yolo_labels(label_path_for(img, coco8_root), w, h)
        items.append((img, gt))
    return items


# -------------------- transforms (synthetic; originals untouched) --------------------

def adjust_brightness(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(factor)


def apply_blur(img: Image.Image, radius: float) -> Image.Image:
    if radius <= 0:
        return img.copy()
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_gaussian_noise(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    noise = rng.normal(0.0, sigma, arr.shape)
    out = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def apply_occlusion(img: Image.Image, gt: list[dict], frac: float, rng: np.random.Generator) -> Image.Image:
    """Cover `frac` of each GT box area with an opaque rectangle (synthetic partial occlusion)."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for g in gt:
        x1, y1, x2, y2 = g["xyxy"]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        # place a rectangle covering ~frac of box
        ow, oh = bw * np.sqrt(frac), bh * np.sqrt(frac)
        if ow < 1 or oh < 1:
            continue
        max_ox = max(0.0, bw - ow)
        max_oy = max(0.0, bh - oh)
        ox = x1 + float(rng.uniform(0, max_ox)) if max_ox > 0 else x1
        oy = y1 + float(rng.uniform(0, max_oy)) if max_oy > 0 else y1
        color = tuple(int(c) for c in rng.integers(0, 256, size=3))
        draw.rectangle([ox, oy, ox + ow, oy + oh], fill=color)
    return out


def save_transform(img: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=95)
    return path


def plot_metric_curves(csv_path: Path, png_path: Path, x_key: str, title: str, x_label: str):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    if not rows:
        # empty plot marker
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "No data", ha="center")
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return
    xs = [float(r[x_key]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, style in [
        ("precision", "-o"),
        ("recall", "-s"),
        ("f1", "-^"),
    ]:
        ys = [float(r[key]) for r in rows]
        ax.plot(xs, ys, style, label=key)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TRANSFORM_DIR.mkdir(parents=True, exist_ok=True)
    run_log = {
        "agent": "agent_3_robustness_system",
        "started_utc": utc_now(),
        "environment": env_info(),
        "experiments": {},
        "failures": [],
    }
    print("ENV:", json.dumps(run_log["environment"], indent=2))

    if not WEIGHTS.exists():
        msg = f"Missing weights {WEIGHTS}"
        run_log["failures"].append(msg)
        (OUT / "run_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")
        raise SystemExit(msg)

    try:
        coco8_root = ensure_coco8()
    except Exception as e:
        run_log["failures"].append(f"COCO8 download failed: {e}")
        (OUT / "run_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")
        raise

    yaml_path = write_coco8_yaml(coco8_root)
    clean_items = load_clean_items(coco8_root)
    print(f"COCO8 val images: {len(clean_items)} at {coco8_root}")
    if not clean_items:
        raise SystemExit("No COCO8 val images")

    print("Loading RT-DETR-L (COCO pretrained)...")
    t_load = time.perf_counter()
    model = RTDETR(str(WEIGHTS))
    load_ms = (time.perf_counter() - t_load) * 1000.0
    print(f"Model load: {load_ms:.0f} ms")

    # Warmup
    _ = predict_boxes(model, str(clean_items[0][0]))
    gc.collect()

    # ========== Baseline on clean images ==========
    print("Baseline clean evaluation...")
    baseline = evaluate_image_list(model, clean_items)
    run_log["experiments"]["baseline_clean"] = {
        k: baseline[k]
        for k in baseline
        if k not in ("per_image", "count_errors")
    }
    run_log["experiments"]["baseline_clean"]["per_image_summary"] = baseline["per_image"]

    # ========== C1 Brightness ==========
    print("C1 Brightness robustness...")
    bright_factors = [0.4, 0.7, 1.0, 1.3, 1.6, 2.0]
    bright_rows = []
    try:
        for fac in bright_factors:
            items = []
            for img_path, gt in clean_items:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    out = adjust_brightness(im, fac)
                dest = TRANSFORM_DIR / "brightness" / f"f{fac:.1f}_{img_path.name}"
                save_transform(out, dest)
                items.append((dest, gt))
            m = evaluate_image_list(model, items)
            bright_rows.append(
                {
                    "condition_type": "synthetic_brightness",
                    "brightness_factor": fac,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "count_mae": m["count_mae"],
                    "count_rmse": m["count_rmse"],
                    "mean_latency_ms": m["mean_latency_ms"],
                    "n_images": len(items),
                    "notes": "PIL ImageEnhance.Brightness; originals unchanged",
                }
            )
            gc.collect()
        write_csv(
            OUT / "brightness_robustness.csv",
            list(bright_rows[0].keys()),
            bright_rows,
        )
        plot_metric_curves(
            OUT / "brightness_robustness.csv",
            OUT / "brightness_robustness.png",
            "brightness_factor",
            "C1 Brightness Robustness (COCO8 val, RT-DETR-L COCO)",
            "Brightness factor (1.0 = original)",
        )
        run_log["experiments"]["C1"] = {"status": "COMPLETED", "rows": bright_rows}
    except Exception as e:
        run_log["experiments"]["C1"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C1: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== C2 Blur ==========
    print("C2 Blur robustness...")
    blur_radii = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
    blur_rows = []
    try:
        for rad in blur_radii:
            items = []
            for img_path, gt in clean_items:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    out = apply_blur(im, rad)
                dest = TRANSFORM_DIR / "blur" / f"r{rad:.1f}_{img_path.name}"
                save_transform(out, dest)
                items.append((dest, gt))
            m = evaluate_image_list(model, items)
            blur_rows.append(
                {
                    "condition_type": "synthetic_gaussian_blur",
                    "blur_radius_px": rad,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "count_mae": m["count_mae"],
                    "count_rmse": m["count_rmse"],
                    "mean_latency_ms": m["mean_latency_ms"],
                    "n_images": len(items),
                    "notes": "PIL GaussianBlur; originals unchanged",
                }
            )
            gc.collect()
        write_csv(OUT / "blur_robustness.csv", list(blur_rows[0].keys()), blur_rows)
        plot_metric_curves(
            OUT / "blur_robustness.csv",
            OUT / "blur_robustness.png",
            "blur_radius_px",
            "C2 Blur Robustness (COCO8 val, RT-DETR-L COCO)",
            "Gaussian blur radius (px)",
        )
        run_log["experiments"]["C2"] = {"status": "COMPLETED", "rows": blur_rows}
    except Exception as e:
        run_log["experiments"]["C2"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C2: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== C3 Noise ==========
    print("C3 Noise robustness...")
    noise_sigmas = [0.0, 5.0, 15.0, 25.0, 40.0, 60.0]
    noise_rows = []
    try:
        for sig in noise_sigmas:
            rng = np.random.default_rng(SEED + int(sig * 10))
            items = []
            for img_path, gt in clean_items:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    out = apply_gaussian_noise(im, sig, rng) if sig > 0 else im.copy()
                dest = TRANSFORM_DIR / "noise" / f"s{sig:.0f}_{img_path.name}"
                save_transform(out, dest)
                items.append((dest, gt))
            m = evaluate_image_list(model, items)
            noise_rows.append(
                {
                    "condition_type": "synthetic_gaussian_noise",
                    "noise_sigma": sig,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "count_mae": m["count_mae"],
                    "count_rmse": m["count_rmse"],
                    "mean_latency_ms": m["mean_latency_ms"],
                    "n_images": len(items),
                    "notes": "Additive Gaussian noise on RGB uint8; originals unchanged",
                }
            )
            gc.collect()
        write_csv(OUT / "noise_robustness.csv", list(noise_rows[0].keys()), noise_rows)
        plot_metric_curves(
            OUT / "noise_robustness.csv",
            OUT / "noise_robustness.png",
            "noise_sigma",
            "C3 Image-Noise Robustness (COCO8 val, RT-DETR-L COCO)",
            "Gaussian noise sigma (pixel intensity)",
        )
        run_log["experiments"]["C3"] = {"status": "COMPLETED", "rows": noise_rows}
    except Exception as e:
        run_log["experiments"]["C3"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C3: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== C4 Occlusion ==========
    print("C4 Occlusion robustness...")
    occ_fracs = [0.0, 0.15, 0.30, 0.50, 0.70]
    occ_rows = []
    try:
        for frac in occ_fracs:
            rng = np.random.default_rng(SEED + int(frac * 100))
            items = []
            for img_path, gt in clean_items:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    out = apply_occlusion(im, gt, frac, rng) if frac > 0 else im.copy()
                dest = TRANSFORM_DIR / "occlusion" / f"o{frac:.2f}_{img_path.name}"
                save_transform(out, dest)
                items.append((dest, gt))
            m = evaluate_image_list(model, items)
            occ_rows.append(
                {
                    "condition_type": "synthetic_partial_occlusion",
                    "occlusion_fraction_per_box": frac,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "count_mae": m["count_mae"],
                    "count_rmse": m["count_rmse"],
                    "mean_latency_ms": m["mean_latency_ms"],
                    "n_images": len(items),
                    "notes": "Opaque random rectangle ~frac of each GT box area; GT labels unchanged (boxes still fully annotated)",
                    "limitation": "Synthetic box-level occlusion only; not natural occlusion; GT still full boxes so localization IoU may fail on heavily covered objects",
                }
            )
            gc.collect()
        write_csv(OUT / "occlusion_robustness.csv", list(occ_rows[0].keys()), occ_rows)
        run_log["experiments"]["C4"] = {"status": "COMPLETED", "rows": occ_rows}
    except Exception as e:
        run_log["experiments"]["C4"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C4: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== C5 Counting error ==========
    print("C5 Object-count error...")
    try:
        m = baseline
        count_payload = {
            "experiment_id": "C5",
            "objective": "Compare predicted vs ground-truth object counts (MAE, RMSE)",
            "dataset": "Ultralytics COCO8 validation split (non-medical)",
            "dataset_version": "coco8 (ultralytics assets v0.0.0)",
            "model": "RT-DETR-L COCO-pretrained (rtdetr-l.pt)",
            "conf_threshold": CONF,
            "iou_match_threshold": IOU_MATCH,
            "n_images": len(clean_items),
            "per_image": m["per_image"],
            "count_errors": m["count_errors"],
            "mae": m["count_mae"],
            "rmse": m["count_rmse"],
            "mean_signed_error": round(float(np.mean(m["count_errors"])), 4) if m["count_errors"] else None,
            "detection_aggregate": {
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
            },
            "software": run_log["environment"],
            "execution_timestamp_utc": utc_now(),
            "interpretation": (
                "Count error is |N_pred - N_gt| per image aggregated as MAE/RMSE. "
                "This uses class-agnostic object cardinality (all COCO classes). "
                "FP and FN both contribute to count error magnitude but cancel in signed error."
            ),
            "limitations": [
                "COCO8 val has only 4 images — high variance; not a large-scale COCO claim.",
                "Counting treats all classes equally; multi-class mix differs from single-class pill apps.",
                "Conf threshold affects predicted counts strongly.",
            ],
        }
        (OUT / "counting_error_metrics.json").write_text(
            json.dumps(count_payload, indent=2), encoding="utf-8"
        )
        run_log["experiments"]["C5"] = {
            "status": "COMPLETED",
            "mae": m["count_mae"],
            "rmse": m["count_rmse"],
        }
    except Exception as e:
        run_log["experiments"]["C5"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C5: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== C6 Error category analysis ==========
    print("C6 Error-category analysis...")
    try:
        fp_examples = []
        fn_examples = []
        localization_weak = []  # matched but low IoU band handled in match already
        class_confusion = []
        for img_path, gt in clean_items:
            preds = predict_boxes(model, str(img_path))
            tp, fp, fn, pairs, matched_gt, matched_pred = match_detections(gt, preds)
            # class-confused: high IoU wrong class
            for pi, p in enumerate(preds):
                if pi in matched_pred:
                    continue
                for j, g in enumerate(gt):
                    iou = box_iou(p["xyxy"], g["xyxy"])
                    if iou >= IOU_MATCH and g["cls"] != p["cls"]:
                        class_confusion.append(
                            {
                                "image": img_path.name,
                                "gt_cls": g["cls"],
                                "pred_cls": p["cls"],
                                "iou": round(iou, 3),
                                "conf": round(p["conf"], 3),
                                "category": "class_confusion_fp",
                            }
                        )
            for pi, p in enumerate(preds):
                if pi not in matched_pred:
                    # check if background FP (no gt IoU>=0.1) or localization miss
                    max_iou = max((box_iou(p["xyxy"], g["xyxy"]) for g in gt), default=0.0)
                    cat = "background_false_positive" if max_iou < 0.1 else "localization_or_duplicate_fp"
                    if any(
                        c["image"] == img_path.name
                        and c["pred_cls"] == p["cls"]
                        and abs(c["conf"] - p["conf"]) < 1e-6
                        for c in class_confusion
                    ):
                        cat = "class_confusion_fp"
                    fp_examples.append(
                        {
                            "image": img_path.name,
                            "pred_cls": p["cls"],
                            "conf": round(p["conf"], 3),
                            "xyxy": [round(x, 1) for x in p["xyxy"]],
                            "max_iou_any_gt": round(max_iou, 3),
                            "category": cat,
                        }
                    )
            for j, g in enumerate(gt):
                if j not in matched_gt:
                    max_iou = max(
                        (
                            box_iou(p["xyxy"], g["xyxy"])
                            for p in preds
                            if p["cls"] == g["cls"]
                        ),
                        default=0.0,
                    )
                    cat = "missed_detection_fn" if max_iou < 0.1 else "low_iou_or_low_conf_fn"
                    fn_examples.append(
                        {
                            "image": img_path.name,
                            "gt_cls": g["cls"],
                            "xyxy": [round(x, 1) for x in g["xyxy"]],
                            "max_iou_same_cls_pred": round(max_iou, 3),
                            "category": cat,
                        }
                    )
            for gj, pi, iou in pairs:
                if iou < 0.75:
                    localization_weak.append(
                        {
                            "image": img_path.name,
                            "iou": round(iou, 3),
                            "gt_cls": gt[gj]["cls"],
                            "pred_cls": preds[pi]["cls"],
                            "category": "weak_localization_tp_iou_0.5_0.75",
                        }
                    )

        # category tallies
        def tally(examples, key="category"):
            d = {}
            for e in examples:
                d[e[key]] = d.get(e[key], 0) + 1
            return d

        md_lines = [
            "# C6 Error-Category Analysis",
            "",
            f"- **Timestamp (UTC):** {utc_now()}",
            f"- **Dataset:** COCO8 val (n={len(clean_items)}), non-medical",
            f"- **Model:** RT-DETR-L COCO-pretrained (`rtdetr-l.pt`)",
            f"- **Matching:** class-aware greedy IoU ≥ {IOU_MATCH}, conf ≥ {CONF}",
            "",
            "## Aggregate",
            f"- TP={baseline['tp']}, FP={baseline['fp']}, FN={baseline['fn']}",
            f"- Precision={baseline['precision']}, Recall={baseline['recall']}, F1={baseline['f1']}",
            "",
            "## False-positive categories",
            f"- Counts: `{tally(fp_examples)}`",
            "",
            "### Representative FP examples (up to 10)",
        ]
        for e in fp_examples[:10]:
            md_lines.append(f"- `{e}`")
        md_lines += [
            "",
            "## False-negative categories",
            f"- Counts: `{tally(fn_examples)}`",
            "",
            "### Representative FN examples (up to 10)",
        ]
        for e in fn_examples[:10]:
            md_lines.append(f"- `{e}`")
        md_lines += [
            "",
            "## Class confusion (IoU≥0.5, wrong class)",
            f"- Count: {len(class_confusion)}",
        ]
        for e in class_confusion[:10]:
            md_lines.append(f"- `{e}`")
        md_lines += [
            "",
            "## Weak localization (TP with 0.5 ≤ IoU < 0.75)",
            f"- Count: {len(localization_weak)}",
        ]
        for e in localization_weak[:10]:
            md_lines.append(f"- `{e}`")
        md_lines += [
            "",
            "## Interpretation",
            "- Background FPs are predictions with negligible overlap to any GT.",
            "- Localization/duplicate FPs overlap a GT but fail matching (duplicate or borderline IoU/class).",
            "- Missed detections are GT with no same-class prediction nearby.",
            "- Class confusions indicate semantic errors under COCO's 80-class taxonomy.",
            "",
            "## Limitations",
            "- Tiny COCO8 split; category rates are illustrative, not population estimates.",
            "- Greedy matching is an approximation of Hungarian assignment used in DETR training.",
            "- Application default conf (0.50) differs from this eval conf (0.25); FP rates change with threshold.",
            "",
            "## Condition type",
            "- Natural COCO8 images only (no synthetic corruption in C6).",
        ]
        (OUT / "error_analysis.md").write_text("\n".join(md_lines), encoding="utf-8")
        run_log["experiments"]["C6"] = {
            "status": "COMPLETED",
            "fp_tally": tally(fp_examples),
            "fn_tally": tally(fn_examples),
            "class_confusion": len(class_confusion),
        }
    except Exception as e:
        run_log["experiments"]["C6"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C6: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== C7 Repeated inference consistency ==========
    print("C7 Repeated-inference consistency...")
    try:
        n_reps = 5
        consistency = {
            "experiment_id": "C7",
            "n_repetitions": n_reps,
            "conf": CONF,
            "seed_fixed": SEED,
            "images": {},
            "summary": {},
            "execution_timestamp_utc": utc_now(),
        }
        count_stds = []
        box_count_identical = 0
        total_img = 0
        for img_path, gt in clean_items:
            total_img += 1
            runs = []
            for rep in range(n_reps):
                preds = predict_boxes(model, str(img_path))
                # deterministic signature: sorted (cls, round conf 4, round xyxy 1)
                sig = tuple(
                    sorted(
                        (
                            p["cls"],
                            round(p["conf"], 4),
                            tuple(round(x, 1) for x in p["xyxy"]),
                        )
                        for p in preds
                    )
                )
                runs.append(
                    {
                        "rep": rep,
                        "n_pred": len(preds),
                        "mean_conf": round(float(np.mean([p["conf"] for p in preds])), 4)
                        if preds
                        else None,
                        "signature": str(sig),
                    }
                )
            n_preds = [r["n_pred"] for r in runs]
            sigs = {r["signature"] for r in runs}
            identical = len(sigs) == 1
            if identical:
                box_count_identical += 1
            count_stds.append(float(np.std(n_preds)))
            consistency["images"][img_path.name] = {
                "runs": runs,
                "n_pred_mean": float(np.mean(n_preds)),
                "n_pred_std": float(np.std(n_preds)),
                "all_signatures_identical": identical,
                "unique_signatures": len(sigs),
            }
        consistency["summary"] = {
            "fraction_images_identical_signatures": round(box_count_identical / total_img, 4)
            if total_img
            else None,
            "mean_count_std_across_images": round(float(np.mean(count_stds)), 6) if count_stds else None,
            "max_count_std": round(float(np.max(count_stds)), 6) if count_stds else None,
            "possible_variation_sources": [
                "Floating-point non-associativity (generally deterministic on single CPU thread)",
                "DataLoader/worker nondeterminism (not used here; single-image predict)",
                "cuDNN/CUDA nondeterminism (CUDA unavailable on this host)",
                "Ultralytics internal augment flags (disabled at predict with defaults)",
            ],
            "observed": (
                "If all signatures identical, inference is bit-stable for this host/config."
            ),
        }
        (OUT / "inference_consistency.json").write_text(
            json.dumps(consistency, indent=2), encoding="utf-8"
        )
        run_log["experiments"]["C7"] = {
            "status": "COMPLETED",
            "summary": consistency["summary"],
        }
    except Exception as e:
        run_log["experiments"]["C7"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C7: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== C8 End-to-end system performance ==========
    print("C8 End-to-end system performance...")
    try:
        proc = psutil.Process(os.getpid())
        ram_before = proc.memory_info().rss / (1024**2)
        # Simulate application pipeline stages without modifying server.py
        e2e_rows = []
        # rendering estimate: draw boxes with PIL
        for img_path, gt in clean_items:
            # upload read
            t0 = time.perf_counter()
            raw = Path(img_path).read_bytes()
            t_upload = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            pil = Image.open(img_path).convert("RGB")
            w, h = pil.size
            t_pre = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            preds = predict_boxes(model, pil, conf=0.50)  # app default conf
            t_inf = (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            # postprocess stratification like server
            tiers = {"high": 0, "medium": 0, "low": 0}
            for p in preds:
                c = p["conf"]
                if c >= 0.70:
                    tiers["high"] += 1
                elif c >= 0.40:
                    tiers["medium"] += 1
                else:
                    tiers["low"] += 1
            t_post = (time.perf_counter() - t3) * 1000.0

            t4 = time.perf_counter()
            canvas = pil.copy()
            draw = ImageDraw.Draw(canvas)
            for p in preds:
                x1, y1, x2, y2 = p["xyxy"]
                draw.rectangle([x1, y1, x2, y2], outline=(128, 0, 32), width=3)
            # encode response-like JPEG
            import io as _io

            buf = _io.BytesIO()
            canvas.save(buf, format="JPEG", quality=90)
            _ = buf.getvalue()
            t_render = (time.perf_counter() - t4) * 1000.0

            total = t_upload + t_pre + t_inf + t_post + t_render
            e2e_rows.append(
                {
                    "image": img_path.name,
                    "bytes": len(raw),
                    "width": w,
                    "height": h,
                    "n_pred_conf50": len(preds),
                    "upload_read_ms": round(t_upload, 2),
                    "preprocess_ms": round(t_pre, 2),
                    "inference_ms": round(t_inf, 2),
                    "postprocess_ms": round(t_post, 2),
                    "render_encode_ms": round(t_render, 2),
                    "total_pipeline_ms": round(total, 2),
                    "tiers": tiers,
                }
            )
        ram_after = proc.memory_info().rss / (1024**2)
        vm = psutil.virtual_memory()

        def mean_key(k):
            return round(float(np.mean([r[k] for r in e2e_rows])), 2) if e2e_rows else None

        sys_perf = {
            "experiment_id": "C8",
            "objective": "Measure upload, preprocess, inference, postprocess, render latencies and resource use",
            "method": (
                "In-process pipeline mirroring server.py stages on COCO8 val images; "
                "not a live HTTP measurement (to avoid loading second model copy under low RAM). "
                "Conf=0.50 matches application default."
            ),
            "model_load_ms": round(load_ms, 2),
            "per_image": e2e_rows,
            "means_ms": {
                "upload_read": mean_key("upload_read_ms"),
                "preprocess": mean_key("preprocess_ms"),
                "inference": mean_key("inference_ms"),
                "postprocess": mean_key("postprocess_ms"),
                "render_encode": mean_key("render_encode_ms"),
                "total_pipeline": mean_key("total_pipeline_ms"),
            },
            "resource_usage": {
                "process_rss_before_e2e_mb": round(ram_before, 2),
                "process_rss_after_e2e_mb": round(ram_after, 2),
                "system_ram_total_gb": round(vm.total / (1024**3), 2),
                "system_ram_available_gb": round(vm.available / (1024**3), 2),
                "cuda_available": False,
                "device": DEVICE,
                "checkpoint_size_mb": round(WEIGHTS.stat().st_size / (1024**2), 2),
            },
            "software": run_log["environment"],
            "execution_timestamp_utc": utc_now(),
            "system_limitations": [
                "CPU-only host (Intel-class laptop CPU); no GPU acceleration for inference.",
                f"Low available system RAM at run (~{run_log['environment']['ram_available_gb']} GiB at start); concurrent server+eval risky.",
                "HTTP/network and React canvas GPU times not included in this in-process measurement.",
                "Fine-tuned pill checkpoint (best.pt) is application default but was not used here to keep non-medical COCO evaluation valid.",
            ],
        }
        (OUT / "system_performance.json").write_text(
            json.dumps(sys_perf, indent=2), encoding="utf-8"
        )

        report = f"""# C8 System Performance Report

- **Timestamp (UTC):** {sys_perf['execution_timestamp_utc']}
- **Host:** {run_log['environment']['platform']} / {run_log['environment']['processor']}
- **Software:** Python {run_log['environment']['python']}, torch {run_log['environment']['torch']}, ultralytics {run_log['environment']['ultralytics']}
- **Device:** {DEVICE} (CUDA available: {run_log['environment']['cuda_available']})
- **Weights:** `{WEIGHTS.name}` ({sys_perf['resource_usage']['checkpoint_size_mb']} MB)
- **Model load:** {sys_perf['model_load_ms']} ms

## Mean stage latencies (COCO8 val, conf=0.50)

| Stage | Mean (ms) |
| --- | ---: |
| Upload/read | {sys_perf['means_ms']['upload_read']} |
| Preprocess (PIL RGB) | {sys_perf['means_ms']['preprocess']} |
| Inference (RT-DETR-L) | {sys_perf['means_ms']['inference']} |
| Postprocess (tiering) | {sys_perf['means_ms']['postprocess']} |
| Render/JPEG encode | {sys_perf['means_ms']['render_encode']} |
| **Total pipeline** | **{sys_perf['means_ms']['total_pipeline']}** |

## Resource usage

- Process RSS before E2E block: {sys_perf['resource_usage']['process_rss_before_e2e_mb']} MB
- Process RSS after E2E block: {sys_perf['resource_usage']['process_rss_after_e2e_mb']} MB
- System RAM total / available (end): {sys_perf['resource_usage']['system_ram_total_gb']} / {sys_perf['resource_usage']['system_ram_available_gb']} GiB

## Method notes

{sys_perf['method']}

## Limitations

""" + "\n".join(f"- {x}" for x in sys_perf["system_limitations"])
        (OUT / "system_performance_report.md").write_text(report, encoding="utf-8")
        run_log["experiments"]["C8"] = {
            "status": "COMPLETED",
            "means_ms": sys_perf["means_ms"],
        }
    except Exception as e:
        run_log["experiments"]["C8"] = {"status": "FAILED", "error": str(e)}
        run_log["failures"].append(f"C8: {e}\n{traceback.format_exc()}")
        traceback.print_exc()

    # ========== limitations.md ==========
    lim = f"""# Agent 3 Limitations

## Scope and design

- Experiments use **synthetic corruptions** (brightness, blur, noise, box occlusion) applied to copies under `_synthetic_transforms/`. Original dataset files are never modified.
- Benchmark is **Ultralytics COCO8** (tiny 4-image val split) with **COCO-pretrained RT-DETR-L** (`rtdetr-l.pt`), not the fine-tuned pill checkpoint. This satisfies the non-medical evaluation requirement and matches the pretrained head taxonomy.
- Results are **not** claims about clinical pill-counting reliability or large-scale COCO SOTA.

## Statistical power

- COCO8 val n=4 images → high variance; treat curves as **directional** robustness trends only.
- No multi-seed dataset resampling beyond fixed SEED={SEED} for noise/occlusion RNGs.

## Matching and metrics

- Detection scores use greedy class-aware IoU≥{IOU_MATCH} matching (not full COCO API mAP in every condition, to keep CPU/RAM feasible).
- Counting MAE/RMSE uses cardinality of all predicted vs GT boxes after conf filtering.

## System measurement

- C8 is an **in-process** stage breakdown mirroring `server.py`, not live HTTP+React timings (avoids dual model load on a ~8 GiB RAM, CPU-only host).
- CUDA unavailable; latency is CPU-bound and machine-specific (not comparable to Tesla T4 figures in the product README).

## Failed / blocked items

- See `run_log.json` failures list if any experiment status is FAILED.
- Medical-pills dataset was **not** used (absent locally and out of Agent-3 non-medical scope for comparative claims with Agent 2 constraints).

## Future work

- Scale to COCO val2017 or COCO-C / ImageNet-C-style detection corruptions (Michaelis et al., Hendrycks & Dietterich).
- Official pycocotools mAP under each corruption severity.
- Live HTTP load tests and browser rendering profiling.
- Domain-specific robustness once an approved non-medical multi-object counting set is shared in `research/shared/dataset_manifest.json`.
"""
    (OUT / "limitations.md").write_text(lim, encoding="utf-8")

    # ========== Final report ==========
    def st(eid):
        return run_log["experiments"].get(eid, {}).get("status", "NOT RUN")

    final = f"""# Agent 3 Final Report — Robustness and System Evaluation

- **Completed (UTC):** {utc_now()}
- **Environment:** {json.dumps(run_log['environment'])}
- **Dataset:** COCO8 val (non-medical), synthetic corruptions recorded under `_synthetic_transforms/`
- **Model:** RT-DETR-L COCO-pretrained (`rtdetr-l.pt`), conf={CONF}, imgsz={IMGSZ}, device={DEVICE}
- **Application preserved:** no architecture/weight/app source modifications

## Experiment status

| ID | Title | Status |
| --- | --- | --- |
| C1 | Brightness robustness | {st('C1')} |
| C2 | Blur robustness | {st('C2')} |
| C3 | Image-noise robustness | {st('C3')} |
| C4 | Partial-occlusion robustness | {st('C4')} |
| C5 | Object-count error | {st('C5')} |
| C6 | Error-category analysis | {st('C6')} |
| C7 | Repeated-inference consistency | {st('C7')} |
| C8 | End-to-end system performance | {st('C8')} |

## Baseline (clean COCO8 val)

- Precision={baseline.get('precision')}, Recall={baseline.get('recall')}, F1={baseline.get('f1')}
- TP/FP/FN={baseline.get('tp')}/{baseline.get('fp')}/{baseline.get('fn')}
- Count MAE={baseline.get('count_mae')}, RMSE={baseline.get('count_rmse')}

## C1–C4 robustness (summary)

See CSV/PNG artifacts:

- `brightness_robustness.csv` / `.png`
- `blur_robustness.csv` / `.png`
- `noise_robustness.csv` / `.png`
- `occlusion_robustness.csv`

Synthetic conditions only; do not equate to natural lighting/motion/sensor noise distributions.

## C5 counting

See `counting_error_metrics.json` (MAE/RMSE on clean split).

## C6 error patterns

See `error_analysis.md` for FP/FN category tallies and examples.

## C7 consistency

See `inference_consistency.json` for per-image repeated signatures.

## C8 latency / resources

See `system_performance.json` and `system_performance_report.md`.

## Graphs and tables

All numeric tables are CSV/JSON under this directory; plots are PNG for C1–C3.

## Limitations and future work

See `limitations.md`. Do not over-generalize these measurements to production pill reliability.

## Failures

{json.dumps(run_log.get('failures', []), indent=2)}
"""
    (OUT / "AGENT3_FINAL_REPORT.md").write_text(final, encoding="utf-8")

    run_log["finished_utc"] = utc_now()
    (OUT / "run_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")
    print("DONE", run_log["finished_utc"])
    for eid in ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]:
        print(eid, st(eid))


if __name__ == "__main__":
    main()
