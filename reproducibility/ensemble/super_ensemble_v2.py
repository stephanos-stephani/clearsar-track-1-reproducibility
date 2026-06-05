"""Super-ensemble v2: 6 models (original 5 + v5 consensus pseudo-labels)."""
import json
import numpy as np
from collections import defaultdict
from ensemble_boxes import weighted_boxes_fusion

# Model predictions and weights
MODELS = [
    ("submission_codetr_v2_tta.json", 1.0),      # Best on test (0.4768)
    ("submission_codetr_v1_tta.json", 1.0),       # Co-DETR v1 (0.436 val)
    ("submission_codetr_swinl_tta.json", 0.7),    # Different backbone (0.421 val)
    ("submission_rfdetr_large_tta.json", 0.5),    # Architecture diversity (0.403 val)
    ("submission_rfdetr_tta.json", 0.4),           # More diversity (0.396 val)
    ("submission_v5_tta.json", 0.9),               # v5 consensus pseudo-labels (0.4823 test, 0.502 val)
]

OUTPUT = "submission_super_ensemble_v2.json"
IOU_THR = 0.55
SKIP_BOX_THR = 0.005
IMG_SIZE = 1024

def load_preds_by_image(path):
    """Load predictions grouped by image_id."""
    with open(path) as f:
        preds = json.load(f)
    by_img = defaultdict(lambda: ([], [], []))
    for p in preds:
        img_id = p['image_id']
        x, y, w, h = p['bbox']
        by_img[img_id][0].append([x/IMG_SIZE, y/IMG_SIZE, (x+w)/IMG_SIZE, (y+h)/IMG_SIZE])
        by_img[img_id][1].append(p['score'])
        by_img[img_id][2].append(0)
    return by_img

def main():
    print("Loading predictions...")
    all_preds = []
    weights = []
    for path, w in MODELS:
        print(f"  {path} (weight={w})")
        all_preds.append(load_preds_by_image(path))
        weights.append(w)

    all_image_ids = set()
    for preds in all_preds:
        all_image_ids.update(preds.keys())
    print(f"Total images: {len(all_image_ids)}")

    results = []
    for i, image_id in enumerate(sorted(all_image_ids)):
        if (i + 1) % 100 == 0:
            print(f"  Merging {i+1}/{len(all_image_ids)}...")

        boxes_list = []
        scores_list = []
        labels_list = []

        for preds in all_preds:
            if image_id in preds:
                boxes_list.append(preds[image_id][0])
                scores_list.append(preds[image_id][1])
                labels_list.append(preds[image_id][2])
            else:
                boxes_list.append([])
                scores_list.append([])
                labels_list.append([])

        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
            boxes_list, scores_list, labels_list,
            weights=weights,
            iou_thr=IOU_THR,
            skip_box_thr=SKIP_BOX_THR,
        )

        for box, score in zip(fused_boxes, fused_scores):
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = x1*IMG_SIZE, y1*IMG_SIZE, x2*IMG_SIZE, y2*IMG_SIZE
            results.append({
                "image_id": image_id,
                "category_id": 1,
                "bbox": [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                "score": float(score)
            })

    with open(OUTPUT, 'w') as f:
        json.dump(results, f)

    scores = [r['score'] for r in results]
    imgs = len(set(r['image_id'] for r in results))
    high = len([s for s in scores if s > 0.3])
    high5 = len([s for s in scores if s > 0.5])
    print(f"\n=== Super Ensemble v2 (6 models) ===")
    print(f"Total detections: {len(results)}")
    print(f"Images with detections: {imgs}/786")
    print(f"Score range: {min(scores):.4f} - {max(scores):.4f}")
    print(f"High confidence (>0.3): {high}")
    print(f"Very high confidence (>0.5): {high5}")
    print(f"Saved to {OUTPUT}")

if __name__ == '__main__':
    main()
