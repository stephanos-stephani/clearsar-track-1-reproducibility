# ClearSAR Reproducibility Package

This package is for the ClearSAR Track 1 reproducibility check for team
Clearly Not, final submission super_ensemble_v2_xyxy_round.

It has two reproducibility levels:

1. final-from-contributors: deterministic, CPU-capable reproduction of the
   exact submitted submission.json from the six saved contributor prediction
   JSON files. This is the fastest and most robust check.
2. underlying-inference: GPU/CUDA reproduction of those six contributor JSON
   files from the saved model weights and test images, then the same ensemble
   and endpoint-rounding postprocess.

Training is documented in TRAINING_WRITEUP.md. The saved checkpoints are the
practical starting point for full inference reproduction, while the saved
contributor prediction files are the exact inputs for the final deterministic
ensemble reproduction.

For a concise description of the final ensemble, including methodology
diagrams, see METHODOLOGY.md. In short, the final submission is a
weighted boxes fusion ensemble over six saved contributor prediction JSONs:
Co-DETR v2 (weight 1.0), Co-DETR v1 (1.0), Co-DETR Swin-L (0.7), RF-DETR Large
(0.5), RF-DETR Base (0.4), and Co-DETR v5 consensus (0.9), followed by integer
XYXY endpoint rounding.

For file provenance, see FILE_AUDIT.md. For the GitHub Release asset bundle
and hashes, see EXTERNAL_ARTIFACTS.md. The six constituent models are
documented under models/.

## Required Assets

Run these commands from the repository root. The Docker container expects the
ClearSAR project directory to be mounted at /clearsar.

The source code and documentation are tracked in git. Large files are provided
as GitHub Release assets for this repository:

- `clearsar_fast_exact_artifacts_20260601.zip` contains the six saved
  contributor prediction JSONs plus the final submitted JSON/ZIP.
- All six model checkpoints are provided as release assets. The four Co-DETR
  checkpoints are split into `.part-*` files and must be reassembled before
  running full checkpoint inference.

See EXTERNAL_ARTIFACTS.md for the exact release asset names, sizes, and
SHA-256 hashes.

Final contributor prediction files:

- submission_codetr_v2_tta.json
- submission_codetr_v1_tta.json
- submission_codetr_swinl_tta.json
- submission_rfdetr_large_tta.json
- submission_rfdetr_tta.json
- submission_v5_tta.json

Final model weights:

- weights/codetr_v2_best_epoch14.pth
- weights/codetr_v1_best_epoch8.pth
- weights/codetr_swinl_best_epoch12.pth
- weights/codetr_v5_consensus_best_ep4.pth
- weights/rfdetr_large_best_ema.pth
- weights/rfdetr_base_best_ema.pth

Challenge data:

- data/images/test/*.png for the final 786 test images.
- data/all_images is useful for training provenance, but the current
  underlying-inference driver reruns every final contributor, including v5,
  against data/images/test/*.png by default so image IDs match the final
  submission artifacts.

Challenge imagery is not redistributed in this repository or its release
assets. Mount the ClearSAR challenge imagery separately before running the full
GPU checkpoint route.

## Build

    cd /path/to/clearsar
    docker build -f reproducibility/docker/Dockerfile -t clearsar-repro:latest .

The image installs:

- a base Python environment for deterministic JSON/WBF reproduction;
- a Co-DETR environment for CUDA inference with mmcv-full/mmdet;
- an RF-DETR environment for RF-DETR Base/Large inference. The Docker build
  accepts `--build-arg RFDETR_VERSION=...` when a specific RF-DETR package
  version is required.

Because the Co-DETR stack is old and CUDA-specific, use an NVIDIA GPU host for
full underlying-model inference.

RF-DETR checkpoint inference is version-sensitive. The tested default container
runtime is pinned for deterministic rebuilds, but RF-DETR low-confidence
detections can differ across RF-DETR/Torch/Torchvision/CUDA versions. The
saved RF-DETR contributor JSONs in the release asset bundle are therefore the
exact inputs for final submission reproduction.

## Fast Exact Check: Final From Saved Contributor Predictions

This reproduces the exact submitted JSON without rerunning neural network
inference:

    docker run --rm \
      -v /path/to/clearsar:/clearsar \
      clearsar-repro:latest \
      reproduce-final \
        --input-dir /clearsar \
        --output-dir /clearsar/reproducibility/out/final_from_contributors \
        --compare-json /clearsar/submission_super_ensemble_v2_xyxy_round.json \
        --compare-zip /clearsar/submission_super_ensemble_v2_xyxy_round.zip

Expected result:

- regenerated Super-Ensemble v2 SHA-256:
  ac03944e93813e742f185ea912fb142069c9fbc547e62abe4fb051c6d9e5dde9
- final rounded JSON SHA-256:
  faae57b601a3638033b4a3f2a0a59935b5bd11095b3b0633bf267ba3127b17ee
- final submitted ZIP SHA-256:
  a533e338fccc9671dbc7667ccfdc6f64e4dd0637ee341a6edabaf482d18cbfe2

Note: a newly created zip can have a different container hash because ZIP
metadata may differ. The package verifies that its submission.json payload is
byte-identical to the submitted payload when the generated JSON order also
matches. The report also includes order-insensitive detection-content fields
because WBF can emit equal-score boxes in environment-dependent order.

## Full GPU Check: Underlying Model Predictions

On a CUDA host with the ClearSAR assets mounted at /clearsar:

    docker run --rm --gpus all \
      -v /path/to/clearsar:/clearsar \
      clearsar-repro:latest \
      reproduce-underlying \
        --clearsar-dir /clearsar \
        --output-dir /clearsar/reproducibility/out/underlying_predictions

This attempts to regenerate the six contributor prediction files from the
saved weights, then runs the same deterministic final reproduction.

If an asset bundle uses v5 images named like test_123.png instead of 123.png,
pass:

    --v5-test-dir /clearsar/data/all_images --v5-glob-pattern 'test_*.png' --v5-image-id-mode test_prefix

The full run is GPU-heavy and is provided as checkpoint provenance. The exact
reproduction anchor is the fast saved-contributor route.

## Validation Summary

- The fast final reproduction regenerated `submission_super_ensemble_v2.json`
  from the six saved contributor JSONs with SHA-256
  `ac03944e93813e742f185ea912fb142069c9fbc547e62abe4fb051c6d9e5dde9`.
- The integer XYXY endpoint-rounding postprocess regenerated the final
  submitted JSON with SHA-256
  `faae57b601a3638033b4a3f2a0a59935b5bd11095b3b0633bf267ba3127b17ee`.
- The submitted ZIP reference hash is
  `a533e338fccc9671dbc7667ccfdc6f64e4dd0637ee341a6edabaf482d18cbfe2`.
- The Docker image has been smoke-tested for all four command entrypoints:
  reproduce-final, codetr-infer, rfdetr-infer, and reproduce-underlying.
- The full checkpoint route executes all six contributor inference jobs and
  feeds the same final ensemble code. This route is included as checkpoint
  provenance; the saved contributor JSON route is the exact final submission
  reproduction path.

## Runtime Notes

- The saved contributor JSON route is deterministic for the provided
  contributor files and is the recommended final-submission reproduction path.
- Full checkpoint inference is executable with the provided checkpoints and
  test images, but RF-DETR outputs are sensitive to package/runtime versions.
  For exact final submission reproduction, use the saved contributor JSONs
  from the release asset bundle.
- Equal-score detections can appear in different JSON order on different
  Python/NumPy platforms. The reproduction report therefore includes both
  byte/order equality and order-insensitive detection-content equality.
- ZIP container hashes can differ when ZIP metadata differs. The package
  compares the `submission.json` payload hash separately from the outer ZIP
  hash so payload differences can be distinguished from archive metadata.
