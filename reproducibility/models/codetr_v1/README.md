# Co-DETR v1 Contributor

Role in final ensemble:

- saved prediction file: `submission_codetr_v1_tta.json`
- ensemble weight: `1.0`
- expected checkpoint artifact: `weights/codetr_v1_best_epoch8.pth`

Included source/config files:

- no custom config is required in this package for inference; the
  underlying route uses the upstream Co-DETR config installed in the Docker
  image at `/opt/Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py`.

Release assets and mounted data required for reproduction:

- checkpoint: `weights/codetr_v1_best_epoch8.pth`
- saved contributor prediction JSON: `submission_codetr_v1_tta.json`
- final test images: `data/images/test/*.png`

Training summary:

- model family: Co-DETR ViT-L
- one-class RFI detector
- selected checkpoint: epoch 8
