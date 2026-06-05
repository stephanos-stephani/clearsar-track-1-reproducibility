# Co-DETR Swin-L Contributor

Role in final ensemble:

- saved prediction file: `submission_codetr_swinl_tta.json`
- ensemble weight: `0.7`
- expected checkpoint artifact: `weights/codetr_swinl_best_epoch12.pth`

Included source/config files:

- shared inference config: `../../configs/co_detr_clearsar_swinl.py`

Release assets and mounted data required for reproduction:

- checkpoint: `weights/codetr_swinl_best_epoch12.pth`
- saved contributor prediction JSON: `submission_codetr_swinl_tta.json`
- final test images: `data/images/test/*.png`
- training log, if requested for provenance: `weights/swinl_training.log`

Training summary:

- model family: Co-DETR Swin-L
- one-class RFI detector
- selected checkpoint: epoch 12
