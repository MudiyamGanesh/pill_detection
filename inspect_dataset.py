import os
import sys
import glob
from pathlib import Path
from PIL import Image
import yaml

def inspect_dataset(data_dir="pills_dataset"):
    root = Path(data_dir).resolve()
    print(f"=== Inspecting Dataset in {root} ===")
    
    # Check directory structure
    expected_dirs = [
        root / "images" / "train",
        root / "images" / "val",
        root / "images" / "test",
        root / "labels" / "train",
        root / "labels" / "val",
        root / "labels" / "test"
    ]
    for d in expected_dirs:
        exists = d.exists() and d.is_dir()
        print(f"Directory {d.relative_to(root)}: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            print(f"Error: missing directory {d}")
            return False

    # Check images and labels consistency
    splits = ["train", "val", "test"]
    stats = {}
    total_imgs = 0
    total_lbls = 0
    total_all_boxes = 0
    
    for split in splits:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        
        images = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg")))
        labels = sorted(list(lbl_dir.glob("*.txt")))
        
        img_stems = {img.stem: img for img in images}
        lbl_stems = {lbl.stem: lbl for lbl in labels}
        
        print(f"\n--- Split: {split} ---")
        print(f"Total images found: {len(images)}")
        print(f"Total labels found: {len(labels)}")
        
        # Check missing pairs
        missing_labels = [stem for stem in img_stems if stem not in lbl_stems]
        missing_images = [stem for stem in lbl_stems if stem not in img_stems]
        
        if missing_labels:
            print(f"Warning: {len(missing_labels)} images have no corresponding label file: {missing_labels[:5]}...")
        else:
            print("Consistency check: All images have corresponding label files.")
            
        if missing_images:
            print(f"Warning: {len(missing_images)} label files have no corresponding image: {missing_images[:5]}...")
        else:
            print("Consistency check: All label files have corresponding images.")

        # Check corrupted images and image properties
        corrupted_images = []
        image_sizes = set()
        for img_path in images:
            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    image_sizes.add(img.size) # (width, height)
            except Exception as e:
                corrupted_images.append((str(img_path), str(e)))
                
        if corrupted_images:
            print(f"Corrupted images found ({len(corrupted_images)}): {corrupted_images}")
        else:
            print(f"Image integrity check: All {len(images)} images are valid and uncorrupted.")
            print(f"Unique image resolutions (W, H): {sorted(list(image_sizes))}")

        # Check annotations and class definitions
        class_ids = set()
        invalid_annotations = []
        total_boxes = 0
        
        for lbl_path in labels:
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for line_no, line in enumerate(lines, 1):
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    invalid_annotations.append((str(lbl_path), line_no, "Invalid parts count", line))
                    continue
                try:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    class_ids.add(cls_id)
                    total_boxes += 1
                    # Check coordinate bounds [0, 1]
                    for c in coords:
                        if c < 0.0 or c > 1.0:
                            invalid_annotations.append((str(lbl_path), line_no, "Coord out of range [0, 1]", line))
                            break
                    # Check bbox width/height > 0
                    if coords[2] <= 0 or coords[3] <= 0:
                        invalid_annotations.append((str(lbl_path), line_no, "Non-positive w or h", line))
                except Exception as e:
                    invalid_annotations.append((str(lbl_path), line_no, str(e), line))
                    
        print(f"Annotation check: Total bounding boxes: {total_boxes}")
        print(f"Class IDs detected: {sorted(list(class_ids))}")
        if invalid_annotations:
            print(f"Invalid annotations ({len(invalid_annotations)}): {invalid_annotations[:5]}")
        else:
            print("Annotation integrity check: All bounding boxes are valid normalized YOLO format.")
            
        stats[split] = {
            "image_count": len(images),
            "label_count": len(labels),
            "box_count": total_boxes,
            "corrupted_images": len(corrupted_images),
            "invalid_annotations": len(invalid_annotations),
            "resolutions": sorted(list(image_sizes)),
            "class_ids": sorted(list(class_ids))
        }
        total_imgs += len(images)
        total_lbls += len(labels)
        total_all_boxes += total_boxes

    print(f"\n=== Overall Dataset Summary ===")
    print(f"Total Images across splits: {total_imgs}")
    print(f"Total Labels across splits: {total_lbls}")
    print(f"Total Bounding Boxes across splits: {total_all_boxes}")
    
    # Verify dataset.yaml
    yaml_path = root / "dataset.yaml"
    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        print(f"\nConfiguration Verification ({yaml_path.name}):")
        print(f"  Root path: {cfg.get('path')}")
        print(f"  Train: {cfg.get('train')}")
        print(f"  Val: {cfg.get('val')}")
        print(f"  Test: {cfg.get('test')}")
        print(f"  Names: {cfg.get('names')}")
        assert cfg.get("train") and cfg.get("val") and cfg.get("test"), "Missing train/val/test in config!"
        assert cfg.get("names") == {0: "pill"} or cfg.get("names") == ["pill"], "Unexpected names!"
        print("  Config verification: PASSED")
    else:
        print(f"Error: {yaml_path} does not exist!")

    return stats

if __name__ == "__main__":
    inspect_dataset()
