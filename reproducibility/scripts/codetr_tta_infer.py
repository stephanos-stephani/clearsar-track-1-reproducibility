#!/usr/bin/env python3
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from mmcv import Config
from mmdet.apis import inference_detector, init_detector


def patch_num_classes(cfg):
    if hasattr(cfg.model, "query_head"):
        cfg.model.query_head.num_classes = 1
    if hasattr(cfg.model, "roi_head"):
        for i in range(len(cfg.model.roi_head)):
            cfg.model.roi_head[i].bbox_head.num_classes = 1
    if hasattr(cfg.model, "bbox_head"):
        for i in range(len(cfg.model.bbox_head)):
            cfg.model.bbox_head[i].num_classes = 1


def flip_boxes_h(bboxes, img_w):
    flipped = bboxes.copy()
    flipped[:, 0] = img_w - bboxes[:, 2]
    flipped[:, 2] = img_w - bboxes[:, 0]
    return flipped


def flip_boxes_v(bboxes, img_h):
    flipped = bboxes.copy()
    flipped[:, 1] = img_h - bboxes[:, 3]
    flipped[:, 3] = img_h - bboxes[:, 1]
    return flipped


def nms(boxes, scores, iou_threshold=0.5):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep


def image_id_from_path(path: str, mode: str) -> int:
    stem = Path(path).stem
    if mode == "test_prefix":
        stem = stem.replace("test_", "")
    return int(stem)


def collect_result(result, threshold):
    if isinstance(result, tuple):
        result = result[0]
    boxes, scores = [], []
    for cls_result in result:
        if isinstance(cls_result, np.ndarray) and len(cls_result) > 0:
            mask = cls_result[:, 4] >= threshold
            if mask.any():
                boxes.append(cls_result[mask, :4])
                scores.append(cls_result[mask, 4])
    return boxes, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--codetr-repo", default=os.environ.get("CODETR_REPO", "/opt/Co-DETR"))
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--score-threshold", type=float, default=0.01)
    p.add_argument("--image-id-mode", choices=["plain", "test_prefix"], default="plain")
    p.add_argument("--glob-pattern", default="*.png")
    args = p.parse_args()

    sys.path.insert(0, args.codetr_repo)
    cfg = Config.fromfile(args.config)
    patch_num_classes(cfg)

    print(f"Loading Co-DETR model: {args.checkpoint}")
    model = init_detector(cfg, args.checkpoint, device=args.device)
    model.CLASSES = ("RFI",)

    test_images = sorted(glob.glob(os.path.join(args.test_dir, args.glob_pattern)))
    print(f"Found {len(test_images)} images")

    out = []
    for i, img_path in enumerate(test_images, 1):
        if i % 50 == 0:
            print(f"Processing {i}/{len(test_images)}")

        image_id = image_id_from_path(img_path, args.image_id_mode)
        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        all_boxes, all_scores = [], []
        for variant, variant_img in [("orig", img), ("hflip", cv2.flip(img, 1)), ("vflip", cv2.flip(img, 0))]:
            if variant == "orig":
                infer_path = img_path
            else:
                infer_path = f"/tmp/clearsar_codetr_{variant}.png"
                cv2.imwrite(infer_path, variant_img)
            boxes, scores = collect_result(inference_detector(model, infer_path), args.score_threshold)
            for b, s in zip(boxes, scores):
                if variant == "hflip":
                    b = flip_boxes_h(b, w)
                elif variant == "vflip":
                    b = flip_boxes_v(b, h)
                all_boxes.append(b)
                all_scores.append(s)

        if not all_boxes:
            continue

        all_boxes = np.concatenate(all_boxes, axis=0)
        all_scores = np.concatenate(all_scores, axis=0)
        keep = nms(all_boxes, all_scores, 0.5)
        for k in keep:
            x1, y1, x2, y2 = all_boxes[k]
            bw, bh = float(x2 - x1), float(y2 - y1)
            if bw > 0 and bh > 0:
                out.append({"image_id": image_id, "category_id": 1, "bbox": [float(x1), float(y1), bw, bh], "score": float(all_scores[k])})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"Saved {len(out)} detections to {args.output}")


if __name__ == "__main__":
    main()

