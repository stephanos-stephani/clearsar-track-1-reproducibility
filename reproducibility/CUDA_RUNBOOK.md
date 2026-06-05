# CUDA Validation Runbook

Purpose: build and test the ClearSAR reproducibility Docker image on an NVIDIA
GPU host for the underlying model prediction path.

## Recommended Instance

- Ubuntu host with Docker and NVIDIA Container Toolkit available.
- GPU with at least 24 GB VRAM for Co-DETR ViT-L/v5 inference. An RTX 3090,
  RTX 4090, RTX A5000/A6000, or better is appropriate.
- Disk: at least 180 GB free if copying the full ClearSAR project directory,
  because weights, data, and prediction artifacts are large.

## Upload

Use rsync rather than baking assets into the Docker image:

    rsync -avh --progress /path/to/clearsar/ root@HOST:/workspace/clearsar/

If bandwidth is tight, the minimum mounted assets for final verification are:

- reproducibility/
- data/images/test/
- data/all_images/ (optional unless using a v5 asset layout with test_*.png names)
- weights/
- submission_*_tta.json files
- submission_super_ensemble_v2_xyxy_round.json
- submission_super_ensemble_v2_xyxy_round.zip

## Build On CUDA Host

    cd /workspace/clearsar
    docker build -f reproducibility/docker/Dockerfile -t clearsar-repro:latest .

## Fast Sanity Check

    docker run --rm \
      -v /workspace/clearsar:/clearsar \
      clearsar-repro:latest \
      reproduce-final \
        --input-dir /clearsar \
        --output-dir /clearsar/reproducibility/out/final_from_contributors \
        --compare-json /clearsar/submission_super_ensemble_v2_xyxy_round.json \
        --compare-zip /clearsar/submission_super_ensemble_v2_xyxy_round.zip

This should finish in minutes. Depending on Python/NumPy ordering of equal-score
detections, the report may show either byte-identical JSON or an order-only
difference. A content-equivalent check has `same_detection_multiset=true`,
`missing_count=0`, and `extra_count=0`.

## RF-DETR Runtime Note

RF-DETR checkpoint replay is sensitive to RF-DETR, Torch, Torchvision, CUDA,
and platform versions, especially for low-confidence detections. The saved
RF-DETR contributor JSONs from the release asset bundle are therefore the exact
inputs for final submission reproduction. The checkpoint route remains useful
for executable provenance.

## Full Underlying Inference Check

    docker run --rm --gpus all \
      -v /workspace/clearsar:/clearsar \
      clearsar-repro:latest \
      reproduce-underlying \
        --clearsar-dir /clearsar \
        --output-dir /clearsar/reproducibility/out/underlying_predictions

This runs Co-DETR v2, Co-DETR v1, Co-DETR Swin-L, Co-DETR v5, RF-DETR Base,
RF-DETR Large, then fuses and rounds the outputs.

This full path verifies that all six contributor checkpoint jobs execute and
feed the same final ensemble code. For exact final submission reproduction, use
the saved contributor JSONs.

The default v5 route uses /clearsar/data/images/test/*.png with plain numeric
image IDs. If the copied bundle instead has v5 test
images named test_123.png, add:

    --v5-test-dir /clearsar/data/all_images --v5-glob-pattern 'test_*.png' --v5-image-id-mode test_prefix

## Optional Component Checks

If dependency conflicts appear, split the check by model family:

    docker run --rm --gpus all -v /workspace/clearsar:/clearsar clearsar-repro:latest reproduce-underlying --clearsar-dir /clearsar --output-dir /clearsar/reproducibility/out/codetr_only --skip-rfdetr

    docker run --rm --gpus all -v /workspace/clearsar:/clearsar clearsar-repro:latest reproduce-underlying --clearsar-dir /clearsar --output-dir /clearsar/reproducibility/out/rfdetr_only --skip-codetr

The deterministic final reproduction from saved contributor files remains the
recommended path.
