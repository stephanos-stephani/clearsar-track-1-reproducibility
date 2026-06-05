import json
import zipfile
from pathlib import Path

from reproducibility.scripts.reproduce_final_from_contributors import (
    apply_final_rounding,
    compare_detection_content,
    compare_zip_payload,
    stats,
    write_json,
    write_zip,
    xyxy_round_int,
)


def test_xyxy_round_int_rounds_endpoints_before_width_height():
    assert xyxy_round_int([10.49, 20.51, 5.49, 6.49]) == [10, 21, 6, 6]


def test_apply_final_rounding_drops_zero_area_boxes():
    preds = [
        {"image_id": "a", "category_id": 1, "bbox": [1.2, 2.2, 3.8, 4.8], "score": 0.9},
        {"image_id": "a", "category_id": 1, "bbox": [1.2, 2.2, 0.1, 4.8], "score": 0.5},
    ]

    rounded = apply_final_rounding(preds)

    assert rounded == [
        {"image_id": "a", "category_id": 1, "bbox": [1, 2, 4, 5], "score": 0.9}
    ]


def test_compare_detection_content_distinguishes_order_only_differences():
    expected = [
        {"image_id": "a", "category_id": 1, "bbox": [1, 2, 3, 4], "score": 0.9},
        {"image_id": "b", "category_id": 1, "bbox": [5, 6, 7, 8], "score": 0.8},
    ]
    actual = list(reversed(expected))

    result = compare_detection_content(expected, actual)

    assert result["same_length"] is True
    assert result["same_order"] is False
    assert result["same_detection_multiset"] is True
    assert result["missing_count"] == 0
    assert result["extra_count"] == 0
    assert result["order_only_difference"] is True


def test_stats_reports_expected_detection_summary():
    preds = [
        {"image_id": "a", "score": 0.1},
        {"image_id": "a", "score": 0.4},
        {"image_id": "b", "score": 0.6},
    ]

    assert stats(preds) == {
        "detections": 3,
        "images": 2,
        "score_min": 0.1,
        "score_median": 0.4,
        "score_max": 0.6,
        "score_gt_03": 2,
        "score_gt_05": 1,
    }


def test_write_zip_and_compare_payload(tmp_path: Path):
    json_path = tmp_path / "submission.json"
    zip_path = tmp_path / "submission.zip"
    payload = [{"image_id": "a", "category_id": 1, "bbox": [1, 2, 3, 4], "score": 0.9}]

    write_json(json_path, payload)
    write_zip(zip_path, json_path)

    with zipfile.ZipFile(zip_path) as z:
        assert z.namelist() == ["submission.json"]
        assert json.loads(z.read("submission.json")) == payload

    _, matches = compare_zip_payload(zip_path, json_path)
    assert matches is True
