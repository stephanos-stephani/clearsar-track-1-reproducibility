"""Create 5-fold stratified CV splits for ClearSAR training.

Stratifies by number of annotations per image (binned) to ensure
each fold has similar annotation density distribution.

Outputs: data/annotations/fold_{0-4}_train.json, fold_{0-4}_val.json
"""
import json
import os
import random
from collections import Counter, defaultdict

SEED = 42
N_FOLDS = 5
ANN_FILE = "data/annotations/instances_train.json"
OUT_DIR = "data/annotations"

def main():
    random.seed(SEED)
    
    with open(ANN_FILE) as f:
        data = json.load(f)
    
    images = data["images"]
    annotations = data["annotations"]
    categories = data["categories"]
    
    # Count annotations per image
    img_ann_count = Counter()
    for ann in annotations:
        img_ann_count[ann["image_id"]] += 1
    
    # Bin images by annotation count for stratification
    # Bins: 0, 1, 2, 3-4, 5-7, 8+
    def get_bin(count):
        if count == 0: return 0
        if count == 1: return 1
        if count == 2: return 2
        if count <= 4: return 3
        if count <= 7: return 4
        return 5
    
    # Group images by bin
    bin_images = defaultdict(list)
    for img in images:
        count = img_ann_count.get(img["id"], 0)
        bin_images[get_bin(count)].append(img)
    
    # Shuffle within each bin
    for b in bin_images:
        random.shuffle(bin_images[b])
    
    # Assign folds (round-robin within each bin)
    img_to_fold = {}
    for b, imgs in bin_images.items():
        for i, img in enumerate(imgs):
            img_to_fold[img["id"]] = i % N_FOLDS
    
    # Create fold files
    for fold in range(N_FOLDS):
        val_img_ids = {iid for iid, f in img_to_fold.items() if f == fold}
        train_img_ids = {iid for iid, f in img_to_fold.items() if f != fold}
        
        train_images = [img for img in images if img["id"] in train_img_ids]
        val_images = [img for img in images if img["id"] in val_img_ids]
        
        train_anns = [ann for ann in annotations if ann["image_id"] in train_img_ids]
        val_anns = [ann for ann in annotations if ann["image_id"] in val_img_ids]
        
        train_data = {
            "images": train_images,
            "annotations": train_anns,
            "categories": categories
        }
        val_data = {
            "images": val_images,
            "annotations": val_anns,
            "categories": categories
        }
        
        train_path = os.path.join(OUT_DIR, f"fold_{fold}_train.json")
        val_path = os.path.join(OUT_DIR, f"fold_{fold}_val.json")
        
        with open(train_path, "w") as f:
            json.dump(train_data, f)
        with open(val_path, "w") as f:
            json.dump(val_data, f)
        
        # Stats
        train_ann_counts = Counter(ann["image_id"] for ann in train_anns)
        val_ann_counts = Counter(ann["image_id"] for ann in val_anns)
        
        print(f"Fold {fold}: train={len(train_images)} imgs/{len(train_anns)} anns, "
              f"val={len(val_images)} imgs/{len(val_anns)} anns")
        print(f"  Train avg anns/img: {len(train_anns)/max(len(train_ann_counts),1):.1f}, "
              f"Val avg anns/img: {len(val_anns)/max(len(val_ann_counts),1):.1f}")
    
    print(f"\nAll {N_FOLDS} folds written to {OUT_DIR}/")

if __name__ == "__main__":
    main()
