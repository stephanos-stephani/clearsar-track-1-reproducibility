# Referenced File Audit

This audit separates files tracked in git from large reproducibility assets.
The source code and documentation are tracked in git; saved predictions, final
submission files, and model checkpoints are provided as GitHub Release assets
with hashes in `EXTERNAL_ARTIFACTS.md`.

## Included In This Repository

| Reference | Location in this repo |
| --- | --- |
| `reproducibility/README.md` | `reproducibility/README.md` |
| `reproducibility/METHODOLOGY.md` | `reproducibility/METHODOLOGY.md` |
| `reproducibility/EXTERNAL_ARTIFACTS.md` | `reproducibility/EXTERNAL_ARTIFACTS.md` |
| `reproducibility/TRAINING_WRITEUP.md` | `reproducibility/TRAINING_WRITEUP.md` |
| `reproducibility/CUDA_RUNBOOK.md` | `reproducibility/CUDA_RUNBOOK.md` |
| `reproducibility/scripts/reproduce_final_from_contributors.py` | included |
| `reproducibility/scripts/reproduce_underlying.py` | included |
| `reproducibility/scripts/codetr_tta_infer.py` | included |
| `reproducibility/scripts/rfdetr_tta_infer.py` | included |
| `reproducibility/scripts/clearsar-repro` | included |
| `super_ensemble_v2.py` | `reproducibility/ensemble/super_ensemble_v2.py` |
| `codetr_v2/co_detr_clearsar_v2.py` | `reproducibility/models/codetr_v2/co_detr_clearsar_v2.py` |
| `codetr_v2/train_codetr_v2.py` | `reproducibility/models/codetr_v2/train_codetr_v2.py` |
| `v5_reproducibility/pseudo_consensus_v5.py` | `reproducibility/models/codetr_v5_consensus/pseudo_consensus_v5.py` |
| `create_kfold.py` | `reproducibility/models/codetr_v5_consensus/create_kfold.py` |
| `kfold_run_all.py` | `reproducibility/models/codetr_v5_consensus/kfold_run_all.py` |
| `consensus_pseudolabels.py` | `reproducibility/models/codetr_v5_consensus/consensus_pseudolabels.py` |
| `train_rfdetr.py` | `reproducibility/models/rfdetr_base/train_rfdetr.py` and `reproducibility/models/rfdetr_large/train_rfdetr.py` |
| `co_detr_clearsar_swinl.py` | `reproducibility/configs/co_detr_clearsar_swinl.py` |

## Release Assets And Mounted Data

These files are required to run the fast or full reproduction checks, but are
not stored directly in git.

| Reference | Location |
| --- | --- |
| `submission_codetr_v2_tta.json` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `submission_codetr_v1_tta.json` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `submission_codetr_swinl_tta.json` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `submission_rfdetr_large_tta.json` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `submission_rfdetr_tta.json` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `submission_v5_tta.json` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `submission_super_ensemble_v2_xyxy_round.json` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `submission_super_ensemble_v2_xyxy_round.zip` | included in `clearsar_fast_exact_artifacts_20260601.zip` release asset |
| `weights/codetr_v2_best_epoch14.pth` | GitHub Release asset, split as `.part-*` files |
| `weights/codetr_v1_best_epoch8.pth` | GitHub Release asset, split as `.part-*` files |
| `weights/codetr_swinl_best_epoch12.pth` | GitHub Release asset, split as `.part-*` files |
| `weights/codetr_v5_consensus_best_ep4.pth` | GitHub Release asset, split as `.part-*` files |
| `weights/rfdetr_large_best_ema.pth` | GitHub Release asset |
| `weights/rfdetr_base_best_ema.pth` | GitHub Release asset |
| `data/images/test/*.png` | ClearSAR challenge imagery, not redistributed; mount at runtime |
| `data/all_images` | optional v5 image-layout compatibility input, not redistributed; mount at runtime |
| `datasets/v2_augmented/*` | training data/provenance, not needed for final reproduction |
| `kfold_splits/*` | training split provenance, not needed for final reproduction |
| `kfold_preds/fold0_tta.json` through `kfold_preds/fold4_tta.json` | generated fold predictions for pseudo-label regeneration |
| `v5_reproducibility/train_plus_consensus_pseudo.json` | large pseudo-label training annotation |
| `weights/swinl_training.log` | training log/provenance |
| `reproducibility/out/*` | generated reproduction outputs |

## Reworded Ambiguous References

- The writeup now avoids implying that original project-root directories such
  as `codetr_v2/` or `v5_reproducibility/` are present at the repository root.
  Their lightweight source files are under `reproducibility/models/`.
- The full checkpoint script now reads included configs from
  `reproducibility/models/...` instead of old workspace-relative paths.
- The raw v5 notes from the research workspace were not included because they
  referenced many old paths. The cleaned v5 summary lives in
  `reproducibility/models/codetr_v5_consensus/README.md`.
