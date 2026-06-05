# Co-DETR v2 Contributor

Role in final ensemble:

- saved prediction file: `submission_codetr_v2_tta.json`
- ensemble weight: `1.0`
- expected checkpoint artifact: `weights/codetr_v2_best_epoch14.pth`

Included source/config files:

- `co_detr_clearsar_v2.py`
- `train_codetr_v2.py`

Release assets and mounted data required for reproduction:

- checkpoint: `weights/codetr_v2_best_epoch14.pth`
- saved contributor prediction JSON: `submission_codetr_v2_tta.json`
- final test images: `data/images/test/*.png`

Training summary:

- model family: Co-DETR ViT-L / `co_dino_5scale_vit_large_coco`
- one-class detector with `num_classes=1`
- seed: `42`
- optimizer: AdamW, learning rate `1e-5`
- schedule: epoch-based, up to 15 epochs
- selected checkpoint: epoch 14
