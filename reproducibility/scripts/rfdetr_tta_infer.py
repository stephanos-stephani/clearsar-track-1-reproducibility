#!/usr/bin/env python3
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def nms(boxes, scores, iou_threshold=0.5):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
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
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep


def predict(model, img_path, threshold):
    results = model.predict(str(img_path), threshold=threshold)
    boxes, scores = [], []
    if hasattr(results, "xyxy") and len(results.xyxy) > 0:
        for i in range(len(results.xyxy)):
            boxes.append(results.xyxy[i].tolist())
            scores.append(float(results.confidence[i]))
    return boxes, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["base", "large"], required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threshold", type=float, default=0.01)
    args = p.parse_args()

    if args.model == "base":
        from rfdetr import RFDETRBase

        print(f"Loading RF-DETR base: {args.weights}")
        model = RFDETRBase(pretrain_weights=args.weights, num_classes=1)
    else:
        from rfdetr import RFDETRLarge

        print(f"Loading RF-DETR large: {args.weights}")
        try:
            model = RFDETRLarge(pretrain_weights=args.weights, num_classes=1)
        except RuntimeError as exc:
            print(f"RFDETRLarge load failed, trying legacy RFDETRMedium 704px shape: {exc}")
            from rfdetr import RFDETRMedium

            model = RFDETRMedium(
                pretrain_weights=args.weights,
                num_classes=1,
                resolution=704,
                positional_encoding_size=44,
            )

    test_images = sorted(glob.glob(os.path.join(args.test_dir, "*.png")))
    print(f"Found {len(test_images)} images")

    out = []
    for i, img_path in enumerate(test_images, 1):
        if i % 50 == 0:
            print(f"Processing {i}/{len(test_images)}")

        image_id = int(Path(img_path).stem)
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        all_boxes, all_scores = [], []

        tmp_orig = Path("/tmp/clearsar_rfdetr_orig.png")
        img.save(tmp_orig)
        boxes, scores = predict(model, tmp_orig, args.threshold)
        all_boxes.extend(boxes)
        all_scores.extend(scores)

        tmp_h = Path("/tmp/clearsar_rfdetr_h.png")
        img.transpose(Image.FLIP_LEFT_RIGHT).save(tmp_h)
        boxes, scores = predict(model, tmp_h, args.threshold)
        all_boxes.extend([[w - x2, y1, w - x1, y2] for x1, y1, x2, y2 in boxes])
        all_scores.extend(scores)

        tmp_v = Path("/tmp/clearsar_rfdetr_v.png")
        img.transpose(Image.FLIP_TOP_BOTTOM).save(tmp_v)
        boxes, scores = predict(model, tmp_v, args.threshold)
        all_boxes.extend([[x1, h - y2, x2, h - y1] for x1, y1, x2, y2 in boxes])
        all_scores.extend(scores)

        for k in nms(all_boxes, all_scores, 0.5):
            x1, y1, x2, y2 = all_boxes[k]
            out.append({"image_id": image_id, "category_id": 1, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(all_scores[k])})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"Saved {len(out)} detections to {args.output}")


if __name__ == "__main__":
    main()
