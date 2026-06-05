# ClearSAR Method and Training Write-Up

Team Clearly Not's final Track 1 solution is a full-resolution object-detection
ensemble for RFI localization in Sentinel-1 quicklook images. The final
submission was super_ensemble_v2_xyxy_round, Submission #18, with leaderboard
mAP 0.500392 on the public split and 0.443846 on the hidden split.

## Data

The project uses the ClearSAR challenge training and test imagery:

- training images and COCO annotations under the data/ and
  datasets/v2_augmented/ trees;
- 786 test images under data/images/test;
- augmented COCO splits under datasets/v2_augmented/coco;
- k-fold splits under kfold_splits.

The final method does not require retraining during the reproducibility check.
The saved checkpoints listed below are the expected inference starting point.
Source files are tracked in git; saved predictions, final submission files, and
checkpoints are provided as GitHub Release assets. FILE_AUDIT.md lists
where each referenced file is expected.

## Final Contributor Models

The final ensemble combines six saved contributor prediction sets:

| Contributor | Saved prediction file | Saved checkpoint |
|---|---|---|
| Co-DETR ViT-L v2 | submission_codetr_v2_tta.json | weights/codetr_v2_best_epoch14.pth |
| Co-DETR ViT-L v1 | submission_codetr_v1_tta.json | weights/codetr_v1_best_epoch8.pth |
| Co-DETR Swin-L | submission_codetr_swinl_tta.json | weights/codetr_swinl_best_epoch12.pth |
| RF-DETR Large | submission_rfdetr_large_tta.json | weights/rfdetr_large_best_ema.pth |
| RF-DETR Base | submission_rfdetr_tta.json | weights/rfdetr_base_best_ema.pth |
| Co-DETR v5 consensus pseudo-label model | submission_v5_tta.json | weights/codetr_v5_consensus_best_ep4.pth |

The ensemble weights are:

- Co-DETR v2: 1.0
- Co-DETR v1: 1.0
- Co-DETR Swin-L: 0.7
- RF-DETR Large: 0.5
- RF-DETR Base: 0.4
- Co-DETR v5 consensus: 0.9

Weighted Boxes Fusion uses IoU threshold 0.55 and skip threshold 0.005.
See METHODOLOGY.md for the exact ensemble implementation and diagrams.

## Co-DETR Training Summary

The Co-DETR contributors were trained as one-class RFI detectors by adapting
Co-DETR object-detection heads to num_classes=1.

The v2 training config is represented by:

- reproducibility/models/codetr_v2/co_detr_clearsar_v2.py
- reproducibility/models/codetr_v2/train_codetr_v2.py

Key v2 settings:

- base model: Co-DETR ViT-L / co_dino_5scale_vit_large_coco;
- seed: 42;
- optimizer: AdamW with learning rate 1e-5;
- schedule: epoch-based training, max 15 epochs;
- final checkpoint used: weights/codetr_v2_best_epoch14.pth.

The Swin-L contributor checkpoint is preserved as:

- weights/codetr_swinl_best_epoch12.pth
- training log: weights/swinl_training.log
- included inference config: reproducibility/configs/co_detr_clearsar_swinl.py

The v1 contributor checkpoint is preserved as:

- weights/codetr_v1_best_epoch8.pth
- its inference path uses the upstream Co-DETR ViT-L config installed in the
  Docker image.

## Consensus Pseudo-Label Contributor

The v5 consensus model was trained by first generating pseudo-labels for the
test set from five k-fold Co-DETR models, then fine-tuning a Co-DETR ViT-L
model on original training data plus consensus pseudo-labeled test images.

Relevant files:

- reproducibility/models/codetr_v5_consensus/create_kfold.py
- reproducibility/models/codetr_v5_consensus/kfold_run_all.py
- kfold_preds/fold0_tta.json through kfold_preds/fold4_tta.json
- reproducibility/models/codetr_v5_consensus/consensus_pseudolabels.py
- reproducibility/models/codetr_v5_consensus/pseudo_consensus_v5.py
- reproducibility/models/codetr_v5_consensus/README.md

Consensus pseudo-labeling uses Weighted Boxes Fusion across five fold
prediction files. Filtering at fused score >=0.15 is used as a multi-model
agreement proxy.

The v5 training config:

- starts from fold3_best.pth;
- uses v5_reproducibility/train_plus_consensus_pseudo.json, which is a large
  generated training annotation mounted only when regenerating the v5 training
  data;
- trains for 8 epochs;
- uses AdamW with learning rate 2e-6;
- validates on fold 0;
- final checkpoint used: weights/codetr_v5_consensus_best_ep4.pth.

## RF-DETR Training Summary

RF-DETR Base and Large contributors use these checkpoints:

- weights/rfdetr_base_best_ema.pth
- weights/rfdetr_large_best_ema.pth

The RF-DETR training entrypoint is train_rfdetr.py. Project notes record
RF-DETR Base at validation mAP 0.3956 and RF-DETR Large at validation mAP
0.4026.

In this repository, the RF-DETR training entrypoint is included under:

- reproducibility/models/rfdetr_base/train_rfdetr.py
- reproducibility/models/rfdetr_large/train_rfdetr.py

## Inference

Each final contributor is inferred on the 786 test images with test-time
augmentation:

- original image;
- horizontal flip;
- vertical flip.

Predictions are converted to COCO detection format with image_id, category_id,
bbox as [x, y, width, height], and score.

## Final Postprocess

After the six contributor files are fused by
reproducibility/ensemble/super_ensemble_v2.py, the final breakthrough step
applies integer rounding to the xyxy endpoints:

1. convert [x, y, w, h] to [x1, y1, x2, y2];
2. round all endpoints with Python round;
3. convert back to [x, y, w, h];
4. drop zero-area boxes.

This produces submission_super_ensemble_v2_xyxy_round.json.

The exact final JSON SHA-256 is:

faae57b601a3638033b4a3f2a0a59935b5bd11095b3b0633bf267ba3127b17ee
