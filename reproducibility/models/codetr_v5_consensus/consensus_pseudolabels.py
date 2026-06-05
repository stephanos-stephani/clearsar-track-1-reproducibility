"""Generate consensus pseudo-labels from 5 k-fold predictions.

Uses WBF to fuse predictions. WBF naturally encodes consensus:
- 5/5 models agree with avg conf 0.5 → fused score ≈ 0.5
- 3/5 models agree with avg conf 0.5 → fused score ≈ 0.3
- 1/5 models agree → fused score ≈ 0.1

So filtering by fused score ≥ 0.15 effectively requires multi-model agreement.

Usage:
    python consensus_pseudolabels.py
    python consensus_pseudolabels.py --min-conf 0.2 --pre-filter 0.05
"""
import json
import os
import argparse
import numpy as np
from collections import defaultdict
from ensemble_boxes import weighted_boxes_fusion
from PIL import Image
import time
import warnings
warnings.filterwarnings('ignore')

PRED_DIR = 'kfold_preds'
TEST_DIR = 'data/images/test'
TRAIN_ANN = 'kfold_splits/full_train.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--min-conf', type=float, default=0.15,
                        help='Min fused WBF confidence (0.15 ≈ 3/5 models agreeing)')
    parser.add_argument('--pre-filter', type=float, default=0.05,
                        help='Pre-filter individual fold predictions by score')
    parser.add_argument('--iou-thr', type=float, default=0.5, help='WBF IoU threshold')
    parser.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--output', default='data/annotations/train_plus_consensus_pseudo.json')
    parser.add_argument('--stats-only', action='store_true')
    parser.add_argument('--test-id-offset', type=int, default=100000,
                        help='Offset to add to test image IDs to avoid collision with train')
    args = parser.parse_args()

    n_folds = len(args.folds)
    print(f"Consensus pseudo-labeling: min_conf={args.min_conf}, pre_filter={args.pre_filter}, "
          f"iou_thr={args.iou_thr}, folds={args.folds}")

    # Load test image info
    print("\nLoading test images...")
    test_images = []
    for fname in sorted(os.listdir(TEST_DIR)):
        if fname.endswith('.png'):
            img_id = int(fname.replace('.png', ''))
            img = Image.open(os.path.join(TEST_DIR, fname))
            test_images.append({
                'id': img_id, 'file_name': fname,
                'width': img.width, 'height': img.height
            })
    print(f"  {len(test_images)} test images")

    # Load and index fold predictions by image
    print("\nLoading fold predictions...")
    fold_by_img = {f: defaultdict(list) for f in args.folds}
    for fold_id in args.folds:
        t0 = time.time()
        with open(os.path.join(PRED_DIR, f'fold{fold_id}_tta.json')) as fp:
            all_preds = json.load(fp)
        n_kept = 0
        for p in all_preds:
            if p['score'] >= args.pre_filter:
                fold_by_img[fold_id][p['image_id']].append(p)
                n_kept += 1
        print(f"  Fold {fold_id}: {len(all_preds)} → {n_kept} after pre-filter (took {time.time()-t0:.1f}s)")

    # Run WBF per image
    print("\nRunning consensus WBF per image...")
    pseudo_labels = {}
    total_kept = 0
    score_buckets = defaultdict(int)

    t0 = time.time()
    for i, img_info in enumerate(test_images):
        img_id = img_info['id']
        W, H = img_info['width'], img_info['height']

        boxes_list, scores_list, labels_list = [], [], []
        for fold_id in args.folds:
            preds = fold_by_img[fold_id].get(img_id, [])
            if not preds:
                boxes_list.append(np.zeros((0, 4)))
                scores_list.append(np.zeros(0))
                labels_list.append(np.zeros(0))
            else:
                boxes = np.array([[p['bbox'][0] / W, p['bbox'][1] / H,
                                   min((p['bbox'][0] + p['bbox'][2]) / W, 1.0),
                                   min((p['bbox'][1] + p['bbox'][3]) / H, 1.0)]
                                  for p in preds])
                scores = np.array([p['score'] for p in preds])
                boxes_list.append(boxes)
                scores_list.append(scores)
                labels_list.append(np.zeros(len(scores)))

        if all(len(b) == 0 for b in boxes_list):
            pseudo_labels[img_id] = []
            continue

        fused_boxes, fused_scores, _ = weighted_boxes_fusion(
            boxes_list, scores_list, labels_list,
            weights=[1.0] * n_folds, iou_thr=args.iou_thr,
            skip_box_thr=0.01, conf_type='avg'
        )

        labels = []
        for box, score in zip(fused_boxes, fused_scores):
            if score >= args.min_conf:
                x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
                labels.append({
                    'bbox': [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    'score': float(score),
                    'area': round((x2 - x1) * (y2 - y1), 2)
                })
                # Bucket scores for stats
                bucket = int(score * 10) / 10  # 0.1, 0.2, 0.3, ...
                score_buckets[bucket] += 1

        pseudo_labels[img_id] = labels
        total_kept += len(labels)

        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(test_images)} images, {total_kept} labels")

    elapsed = time.time() - t0
    images_with_labels = sum(1 for v in pseudo_labels.values() if v)

    print(f"\n=== Consensus Results ({elapsed:.1f}s) ===")
    print(f"  Total pseudo-labels: {total_kept}")
    print(f"  Images with labels: {images_with_labels}/{len(test_images)}")
    print(f"  Avg labels/image: {total_kept / len(test_images):.1f}")
    print(f"  Score distribution:")
    for bucket in sorted(score_buckets.keys()):
        print(f"    [{bucket:.1f}, {bucket+0.1:.1f}): {score_buckets[bucket]}")

    if args.stats_only:
        return

    # Load original training annotations
    with open(TRAIN_ANN) as f:
        train_data = json.load(f)

    # Build merged COCO annotation
    merged = {
        'images': list(train_data['images']),
        'annotations': list(train_data['annotations']),
        'categories': train_data['categories']
    }

    max_ann_id = max(a['id'] for a in merged['annotations']) if merged['annotations'] else 0
    ann_id = max_ann_id + 1
    cat_id = train_data['categories'][0]['id']

    # Add test images + pseudo annotations (with ID offset to avoid collision)
    offset = args.test_id_offset
    for img_info in test_images:
        orig_id = img_info['id']
        new_id = orig_id + offset
        # Rename file to avoid collision: test_<id>.png
        new_fname = f"test_{orig_id}.png"
        merged['images'].append({
            'id': new_id,
            'file_name': new_fname,
            'width': img_info['width'],
            'height': img_info['height']
        })
        for label in pseudo_labels.get(orig_id, []):
            merged['annotations'].append({
                'id': ann_id,
                'image_id': new_id,
                'category_id': cat_id,
                'bbox': label['bbox'],
                'area': label['area'],
                'iscrowd': 0
            })
            ann_id += 1

    total_pseudo = ann_id - max_ann_id - 1
    print(f"\nMerged dataset:")
    print(f"  Train images: {len(train_data['images'])} ({len(train_data['annotations'])} annotations)")
    print(f"  Test images: {len(test_images)} ({total_pseudo} pseudo-annotations)")
    print(f"  Total: {len(merged['images'])} images, {len(merged['annotations'])} annotations")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(merged, f)
    print(f"  Saved: {args.output}")


if __name__ == '__main__':
    main()
