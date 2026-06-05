# RF-DETR Large Contributor

Role in final ensemble:

- saved prediction file: `submission_rfdetr_large_tta.json`
- ensemble weight: `0.5`
- expected checkpoint artifact: `weights/rfdetr_large_best_ema.pth`

Included source/config files:

- `train_rfdetr.py`
- inference implementation: `../../scripts/rfdetr_tta_infer.py`

Release assets and mounted data required for reproduction:

- checkpoint: `weights/rfdetr_large_best_ema.pth`
- saved contributor prediction JSON: `submission_rfdetr_large_tta.json`
- final test images: `data/images/test/*.png`

Training summary:

- model family: RF-DETR Large
- project notes record validation mAP `0.4026`
- checkpoint replay is runtime-sensitive; saved contributor predictions are
  the exact ensemble input
