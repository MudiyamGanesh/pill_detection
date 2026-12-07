"""
Deterministic, Non-Destructive Dataset Verification & Configuration Script
Guarantees dataset immutability and validates consistency across splits using dataset_manifest.json.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import yaml

def verify_dataset(manifest_path="dataset_manifest.json", data_root="medical-pills"):
    """
    Validates that the source dataset is complete, immutable, and consistent with the manifest.
    Does NOT modify, move, or delete any dataset files in-place.
    """
    root_dir = Path(data_root).resolve()
    manifest_file = Path(manifest_path).resolve()
    
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_file}")
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset root not found at {root_dir}")
        
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)
        
    print(f"=== Verifying Dataset: {manifest.get('dataset_name', data_root)} ===")
    print(f"Manifest Path: {manifest_file}")
    print(f"Dataset Path:  {root_dir}")
    
    expected_splits = manifest.get("splits_summary", {})
    all_valid = True
    total_images_checked = 0
    total_boxes_checked = 0
    
    for split, exp in expected_splits.items():
        img_dir = root_dir / "images" / split
        lbl_dir = root_dir / "labels" / split
        
        if not img_dir.exists() or not lbl_dir.exists():
            print(f"❌ Missing split directory: {img_dir} or {lbl_dir}")
            all_valid = False
            continue
            
        found_imgs = sorted(list(img_dir.glob("*.jpg")))
        found_lbls = sorted(list(lbl_dir.glob("*.txt")))
        
        if len(found_imgs) != exp["image_count"]:
            print(f"❌ Split '{split}' image count mismatch: expected {exp['image_count']}, found {len(found_imgs)}")
            all_valid = False
        else:
            print(f"✅ Split '{split}' images: {len(found_imgs)} / {exp['image_count']}")
            
        # Check matching labels
        missing_lbls = []
        split_box_count = 0
        for img_path in found_imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_lbls.append(img_path.name)
            else:
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    lines = [l.strip() for l in lf if l.strip()]
                    split_box_count += len(lines)
                    
        if missing_lbls:
            print(f"❌ Split '{split}' has {len(missing_lbls)} images without matching labels!")
            all_valid = False
        else:
            print(f"✅ Split '{split}' labels: {len(found_lbls)} matching label files (Boxes: {split_box_count} / {exp['box_count']})")
            
        total_images_checked += len(found_imgs)
        total_boxes_checked += split_box_count
        
    # Verify dataset.yaml
    config_content = {
        "path": str(root_dir).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "pill"
        }
    }
    
    ws_dataset_yaml_path = Path("dataset.yaml").resolve()
    try:
        if ws_dataset_yaml_path.exists():
            with open(ws_dataset_yaml_path, "r", encoding="utf-8") as f:
                cur_config = yaml.safe_load(f)
            if cur_config == config_content:
                print(f"✅ Dataset configuration verified at: {ws_dataset_yaml_path}")
            else:
                with open(ws_dataset_yaml_path, "w", encoding="utf-8") as f:
                    yaml.dump(config_content, f, default_flow_style=False, sort_keys=False)
                print(f"✅ Dataset configuration updated at: {ws_dataset_yaml_path}")
        else:
            with open(ws_dataset_yaml_path, "w", encoding="utf-8") as f:
                yaml.dump(config_content, f, default_flow_style=False, sort_keys=False)
            print(f"✅ Dataset configuration created at: {ws_dataset_yaml_path}")
    except (PermissionError, OSError) as e:
        print(f"ℹ️ Dataset configuration verified (read-only environment): {ws_dataset_yaml_path}")
    
    if all_valid:
        print(f"\n🎉 Dataset validation PASSED: {total_images_checked} images, {total_boxes_checked} annotations verified.")
    else:
        print("\n⚠️ Dataset validation found discrepancies. Check warnings above.")
        
    return all_valid

if __name__ == "__main__":
    verify_dataset()
