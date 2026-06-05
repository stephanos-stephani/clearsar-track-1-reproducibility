# ClearSAR Reproducibility Package

This public repository contains the reproducibility package for the ClearSAR
Track 1 final submission from team Clearly Not:
`super_ensemble_v2_xyxy_round`.

The final submission is a weighted boxes fusion ensemble over six saved
contributor prediction files:

- Co-DETR v2, weight 1.0
- Co-DETR v1, weight 1.0
- Co-DETR Swin-L, weight 0.7
- RF-DETR Large, weight 0.5
- RF-DETR Base, weight 0.4
- Co-DETR v5 consensus, weight 0.9

The fused boxes are then converted to the final submitted variant with integer
XYXY endpoint rounding.

## Submission DAG

![ClearSAR final submission DAG](reproducibility/submission_dag.svg)

<details>
<summary>Editable Mermaid source</summary>

```mermaid
flowchart TD
    T["Final test images<br/>786 SAR PNGs"]

    T --> P1["Co-DETR v2 preprocessing<br/>MMDetection + orig/h/v flip TTA"]
    T --> P2["Co-DETR v1 preprocessing<br/>MMDetection + orig/h/v flip TTA"]
    T --> P3["Co-DETR Swin-L preprocessing<br/>MMDetection + orig/h/v flip TTA"]
    T --> P4["Co-DETR v5 preprocessing<br/>consensus pseudo-label model + same TTA"]
    T --> P5["RF-DETR Large preprocessing<br/>RGB PIL conversion + orig/h/v flip TTA"]
    T --> P6["RF-DETR Base preprocessing<br/>RGB PIL conversion + orig/h/v flip TTA"]

    P1 --> M1["Co-DETR v2 checkpoint"]
    P2 --> M2["Co-DETR v1 checkpoint"]
    P3 --> M3["Co-DETR Swin-L checkpoint"]
    P4 --> M4["Co-DETR v5 consensus checkpoint"]
    P5 --> M5["RF-DETR Large checkpoint"]
    P6 --> M6["RF-DETR Base checkpoint"]

    M1 --> C1["Co-DETR v2 TTA JSON<br/>weight 1.0"]
    M2 --> C2["Co-DETR v1 TTA JSON<br/>weight 1.0"]
    M3 --> C3["Co-DETR Swin-L TTA JSON<br/>weight 0.7"]
    M4 --> C4["Co-DETR v5 TTA JSON<br/>weight 0.9"]
    M5 --> C5["RF-DETR Large TTA JSON<br/>weight 0.5"]
    M6 --> C6["RF-DETR Base TTA JSON<br/>weight 0.4"]

    C1 --> W[Weighted Boxes Fusion]
    C2 --> W
    C3 --> W
    C4 --> W
    C5 --> W
    C6 --> W

    W --> E["Super-Ensemble v2 JSON"]
    E --> F["XYXY endpoint rounding and zero-area filtering"]
    F --> G["Final submission JSON"]
    G --> H["Submitted ZIP"]
```

</details>

Start with:

- [reproducibility/README.md](reproducibility/README.md) for the exact final
  reproduction path and the optional full checkpoint-to-prediction path.
- [reproducibility/METHODOLOGY.md](reproducibility/METHODOLOGY.md) for the
  ensemble definition and methodology diagrams.
- [reproducibility/FILE_AUDIT.md](reproducibility/FILE_AUDIT.md) for a list
  of referenced files and whether they are included in git or provided as
  release assets.
- [reproducibility/EXTERNAL_ARTIFACTS.md](reproducibility/EXTERNAL_ARTIFACTS.md)
  for the GitHub Release asset names and hashes.
- [reproducibility/models/](reproducibility/models/) for one directory per
  constituent model.
- [reproducibility/TRAINING_WRITEUP.md](reproducibility/TRAINING_WRITEUP.md)
  for training provenance.
- [reproducibility/CUDA_RUNBOOK.md](reproducibility/CUDA_RUNBOOK.md) for the
  tested CUDA workflow.

The source code and documentation are tracked in git. Large reproducibility
artifacts are provided as GitHub Release assets for this repository:
the six saved contributor prediction JSONs, the final submitted JSON/ZIP, and
all six model checkpoints. The four Co-DETR checkpoints are split into
`.part-*` release assets and must be reassembled before full checkpoint
inference. ClearSAR challenge imagery is not redistributed in this repository
or its release assets; mount it separately at `data/images/test/*.png` when
running the full GPU route.
