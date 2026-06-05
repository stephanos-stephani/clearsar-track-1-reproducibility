# Methodology and Ensemble Definition

This document describes what the final ClearSAR Track 1 submission does. The
executable source of truth is
`scripts/reproduce_final_from_contributors.py`.

## What the Ensemble Is

The submitted system is a weighted boxes fusion ensemble over six saved
contributor prediction JSON files. Each contributor predicts the same single
class, `category_id=1`, for the 786 final test images. The ensemble does not
retrain models and does not use labels from the test set.

| Contributor file | Model family | Ensemble weight |
| --- | --- | ---: |
| `submission_codetr_v2_tta.json` | Co-DETR, v2 configuration with TTA | 1.0 |
| `submission_codetr_v1_tta.json` | Co-DETR, v1 configuration with TTA | 1.0 |
| `submission_codetr_swinl_tta.json` | Co-DETR Swin-L with TTA | 0.7 |
| `submission_rfdetr_large_tta.json` | RF-DETR Large with TTA | 0.5 |
| `submission_rfdetr_tta.json` | RF-DETR Base with TTA | 0.4 |
| `submission_v5_tta.json` | Co-DETR v5 consensus/pseudo-label configuration with TTA | 0.9 |

The fusion parameters are:

- image size assumption: `1024 x 1024`
- box format read from contributors: COCO `[x, y, width, height]`
- normalized fusion format: `[x1, y1, x2, y2]` in `[0, 1]`
- fusion method: `ensemble_boxes.weighted_boxes_fusion`
- IoU threshold: `0.55`
- skip box threshold: `0.005`
- labels: all detections use label `0` internally because the task is
  single-class; output category is restored as `category_id=1`

After fusion, boxes are converted back to COCO `[x, y, width, height]`. The
final submitted variant applies integer endpoint rounding:

```text
x1 = round(x)
y1 = round(y)
x2 = round(x + width)
y2 = round(y + height)
final_bbox = [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]
```

Any rounded box with zero width or zero height is dropped. This produces
`submission_super_ensemble_v2_xyxy_round.json`, the submitted JSON payload.

## Final Reproduction Route

![Final reproduction route](final_reproduction_route.svg)

<details>
<summary>Editable Mermaid source</summary>

```mermaid
flowchart TD
    A[Six saved contributor JSONs] --> B[Load detections by image_id]
    B --> C[Convert COCO xywh boxes to normalized xyxy]
    C --> D[Weighted Boxes Fusion]
    D --> E[Convert fused boxes back to COCO xywh]
    E --> F[Write submission_super_ensemble_v2.json]
    F --> G[Round x1/y1/x2/y2 endpoints to integers]
    G --> H[Drop zero-area rounded boxes]
    H --> I[Write final JSON and submission ZIP]
    I --> J[Compare SHA-256 and detection multiset with submitted artifact]
```

</details>

This is the primary reproducibility route because it verifies the exact
post-training computation used to make the final submitted file. It is
CPU-capable and deterministic for the saved contributor JSON inputs. On some
platforms, equal-score detections can be emitted in a different JSON order; the
script therefore reports both byte/order equality and order-insensitive
detection-content equality.

## Full Checkpoint Route

![Full checkpoint route](full_checkpoint_route.svg)

<details>
<summary>Editable Mermaid source</summary>

```mermaid
flowchart TD
    A[Test images] --> B1[Co-DETR v2 checkpoint]
    A --> B2[Co-DETR v1 checkpoint]
    A --> B3[Co-DETR Swin-L checkpoint]
    A --> B4[Co-DETR v5 checkpoint]
    A --> B5[RF-DETR Large checkpoint]
    A --> B6[RF-DETR Base checkpoint]
    B1 --> C[Six regenerated contributor JSONs]
    B2 --> C
    B3 --> C
    B4 --> C
    B5 --> C
    B6 --> C
    C --> D[Same weighted boxes fusion and endpoint rounding]
    D --> E[Final JSON comparison report]
```

</details>

This route is included to show that all six saved checkpoints can execute
end-to-end and feed the same final ensemble code. It is more runtime-sensitive
than the saved-contributor route because RF-DETR low-confidence outputs can
differ across RF-DETR, Torch, Torchvision, CUDA, and platform versions.
The saved contributor JSON route is therefore the exact final-submission
reproduction path, while the checkpoint route provides executable checkpoint
provenance.

## Validation Checks

Use these checks to validate the package:

1. Confirm the repository contains source and documentation, and that the large
   release assets listed in `EXTERNAL_ARTIFACTS.md` are available with matching
   hashes.
2. Run the fast final reproduction from the six contributor JSONs and compare
   `reproduction_report.json` against the expected hashes in
   `README.md`.
3. Inspect `compare_json.same_detection_multiset`,
   `missing_count`, `extra_count`, and `order_only_difference` if byte
   equality fails on a different platform.
4. Run the full checkpoint route on a CUDA host with the required weights and
   test images mounted. This route verifies that the saved checkpoints execute
   end-to-end and feed the same final ensemble code.

## Reproducibility Notes

- The exact final anchor is the saved contributor prediction set plus the
  deterministic ensemble/postprocess code.
- Saved RF-DETR contributors are exact inputs to the submitted ensemble.
  Regenerating those files from checkpoints is runtime-sensitive because
  RF-DETR low-confidence outputs can differ across package/runtime versions.
- ZIP container hashes can differ when ZIP metadata differs. The package
  compares the `submission.json` payload hash separately from the outer ZIP
  hash so payload differences can be distinguished from archive metadata.
