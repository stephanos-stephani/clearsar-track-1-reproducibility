# Co-DETR v5 Consensus Contributor

Role in final ensemble:

- saved prediction file: `submission_v5_tta.json`
- ensemble weight: `0.9`
- expected checkpoint artifact: `weights/codetr_v5_consensus_best_ep4.pth`

Included source/config files:

- `pseudo_consensus_v5.py`
- `create_kfold.py`
- `kfold_run_all.py`
- `consensus_pseudolabels.py`

Release assets and mounted data required for reproduction:

- checkpoint: `weights/codetr_v5_consensus_best_ep4.pth`
- saved contributor prediction JSON: `submission_v5_tta.json`
- final test images: `data/images/test/*.png`
- k-fold prediction inputs, if regenerating pseudo-labels:
  `kfold_preds/fold0_tta.json` through `kfold_preds/fold4_tta.json`
- pseudo-label training annotation, if retraining:
  `v5_reproducibility/train_plus_consensus_pseudo.json`

Training summary:

- five k-fold Co-DETR models generated test-set pseudo-label candidates
- Weighted Boxes Fusion across folds produced consensus pseudo-labels
- fused score threshold `>= 0.15` acted as a multi-model agreement proxy
- a Co-DETR ViT-L model was fine-tuned on original training data plus
  consensus pseudo-labeled test images
- selected checkpoint: epoch 4 of the consensus fine-tune
