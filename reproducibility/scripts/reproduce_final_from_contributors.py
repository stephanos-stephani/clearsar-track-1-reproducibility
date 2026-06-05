#!/usr/bin/env python3
import argparse
import hashlib
import json
import statistics
import zipfile
from collections import Counter
from collections import defaultdict
from pathlib import Path

from ensemble_boxes import weighted_boxes_fusion


MODELS = [
    ("submission_codetr_v2_tta.json", 1.0),
    ("submission_codetr_v1_tta.json", 1.0),
    ("submission_codetr_swinl_tta.json", 0.7),
    ("submission_rfdetr_large_tta.json", 0.5),
    ("submission_rfdetr_tta.json", 0.4),
    ("submission_v5_tta.json", 0.9),
]

IOU_THR = 0.55
SKIP_BOX_THR = 0.005
IMG_SIZE = 1024


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_preds_by_image(path: Path):
    with path.open() as f:
        preds = json.load(f)
    by_img = defaultdict(lambda: ([], [], []))
    for p in preds:
        img_id = p["image_id"]
        x, y, w, h = p["bbox"]
        by_img[img_id][0].append([x / IMG_SIZE, y / IMG_SIZE, (x + w) / IMG_SIZE, (y + h) / IMG_SIZE])
        by_img[img_id][1].append(p["score"])
        by_img[img_id][2].append(0)
    return by_img


def build_super_ensemble(input_dir: Path):
    all_preds = []
    weights = []
    for filename, weight in MODELS:
        path = input_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        print(f"Loading {path} weight={weight}")
        all_preds.append(load_preds_by_image(path))
        weights.append(weight)

    all_image_ids = set()
    for preds in all_preds:
        all_image_ids.update(preds.keys())

    results = []
    for i, image_id in enumerate(sorted(all_image_ids), 1):
        if i % 100 == 0:
            print(f"Merging {i}/{len(all_image_ids)}")

        boxes_list, scores_list, labels_list = [], [], []
        for preds in all_preds:
            if image_id in preds:
                boxes_list.append(preds[image_id][0])
                scores_list.append(preds[image_id][1])
                labels_list.append(preds[image_id][2])
            else:
                boxes_list.append([])
                scores_list.append([])
                labels_list.append([])

        fused_boxes, fused_scores, _ = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=weights,
            iou_thr=IOU_THR,
            skip_box_thr=SKIP_BOX_THR,
        )

        for box, score in zip(fused_boxes, fused_scores):
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = x1 * IMG_SIZE, y1 * IMG_SIZE, x2 * IMG_SIZE, y2 * IMG_SIZE
            results.append(
                {
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                }
            )
    return results


def xyxy_round_int(bbox):
    x, y, w, h = map(float, bbox)
    x1 = round(x)
    y1 = round(y)
    x2 = round(x + w)
    y2 = round(y + h)
    return [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]


def apply_final_rounding(preds):
    out = []
    for pred in preds:
        item = dict(pred)
        item["bbox"] = xyxy_round_int(item["bbox"])
        if item["bbox"][2] > 0 and item["bbox"][3] > 0:
            out.append(item)
    return out


def write_json(path: Path, data):
    with path.open("w") as f:
        json.dump(data, f)


def write_zip(path: Path, json_path: Path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(json_path, "submission.json")


def stats(preds):
    scores = [float(p["score"]) for p in preds]
    return {
        "detections": len(preds),
        "images": len({p["image_id"] for p in preds}),
        "score_min": min(scores),
        "score_median": statistics.median(scores),
        "score_max": max(scores),
        "score_gt_03": sum(s > 0.3 for s in scores),
        "score_gt_05": sum(s > 0.5 for s in scores),
    }


def compare_zip_payload(zip_path: Path, expected_json_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        payload = z.read("submission.json")
    expected_hash = sha256_path(expected_json_path)
    payload_hash = sha256_bytes(payload)
    return payload_hash, payload_hash == expected_hash


def detection_key(pred):
    return json.dumps(
        {
            "image_id": pred["image_id"],
            "category_id": pred["category_id"],
            "bbox": pred["bbox"],
            "score": pred["score"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def compare_detection_content(expected, actual):
    expected_counter = Counter(detection_key(p) for p in expected)
    actual_counter = Counter(detection_key(p) for p in actual)
    missing = expected_counter - actual_counter
    extra = actual_counter - expected_counter
    return {
        "same_length": len(expected) == len(actual),
        "same_order": expected == actual,
        "same_detection_multiset": not missing and not extra,
        "missing_count": sum(missing.values()),
        "extra_count": sum(extra.values()),
        "order_only_difference": expected != actual and not missing and not extra,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compare-json", type=Path)
    parser.add_argument("--compare-zip", type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    super_preds = build_super_ensemble(args.input_dir)
    super_path = args.output_dir / "submission_super_ensemble_v2.json"
    write_json(super_path, super_preds)

    final_preds = apply_final_rounding(super_preds)
    final_path = args.output_dir / "submission_super_ensemble_v2_xyxy_round.json"
    write_json(final_path, final_preds)

    zip_path = args.output_dir / "submission_super_ensemble_v2_xyxy_round.zip"
    write_zip(zip_path, final_path)

    report = {
        "super_ensemble_json": {"path": str(super_path), "sha256": sha256_path(super_path), **stats(super_preds)},
        "final_json": {"path": str(final_path), "sha256": sha256_path(final_path), **stats(final_preds)},
        "final_zip": {"path": str(zip_path), "sha256": sha256_path(zip_path)},
    }

    if args.compare_json:
        expected_preds = json.load(args.compare_json.open())
        report["compare_json"] = {
            "path": str(args.compare_json),
            "sha256": sha256_path(args.compare_json),
            "matches_final_json": sha256_path(args.compare_json) == sha256_path(final_path),
            "objects_equal": expected_preds == final_preds,
            **compare_detection_content(expected_preds, final_preds),
        }

    if args.compare_zip:
        payload_hash, payload_matches = compare_zip_payload(args.compare_zip, final_path)
        report["compare_zip"] = {
            "path": str(args.compare_zip),
            "sha256": sha256_path(args.compare_zip),
            "submission_json_payload_sha256": payload_hash,
            "payload_matches_final_json": payload_matches,
        }

    report_path = args.output_dir / "reproduction_report.json"
    write_json(report_path, report)
    print(json.dumps(report, indent=2))
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
