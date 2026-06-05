"""Train Co-DETR v2 with augmented dataset for ClearSAR (1 class)."""
import sys
sys.path.insert(0, '/workspace/Co-DETR')

from mmcv import Config
from mmdet.apis import train_detector, set_random_seed
from mmdet.models import build_detector
from mmdet.datasets import build_dataset

# Load config
cfg = Config.fromfile('/workspace/Co-DETR/co_detr_clearsar_v2.py')

# Override ALL num_classes to 1
cfg.model.query_head.num_classes = 1
for i, rh in enumerate(cfg.model.roi_head):
    cfg.model.roi_head[i].bbox_head.num_classes = 1
for i, bh in enumerate(cfg.model.bbox_head):
    cfg.model.bbox_head[i].num_classes = 1

print(f"query_head num_classes: {cfg.model.query_head.num_classes}")
print(f"roi_head[0] bbox_head num_classes: {cfg.model.roi_head[0].bbox_head.num_classes}")
print(f"bbox_head[0] num_classes: {cfg.model.bbox_head[0].num_classes}")

# Set random seed
set_random_seed(42, deterministic=False)
cfg.seed = 42
cfg.gpu_ids = range(1)
cfg.device = 'cuda'

# Monkey-patch mmcv scatter to work with newer PyTorch
import mmcv.parallel._functions as _mmcv_funcs
import torch
_orig_forward = _mmcv_funcs.Scatter.forward
@staticmethod
def _patched_forward(target_gpus, input):
    target_gpus = [torch.device('cuda', g) if isinstance(g, int) else g for g in target_gpus]
    return _orig_forward(target_gpus, input)
_mmcv_funcs.Scatter.forward = _patched_forward
cfg.work_dir = '/workspace/codetr_v2_output'

# Build dataset
datasets = [build_dataset(cfg.data.train)]
print(f"Training dataset: {len(datasets[0])} images")

# Build model
model = build_detector(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))

# Load pretrained weights
from mmcv.runner import load_checkpoint
print("Loading pretrained Co-DETR ViT-L weights...")
checkpoint = load_checkpoint(model, cfg.load_from, map_location='cpu', strict=False)
print("Weights loaded!")

model.CLASSES = ('RFI',)

# Train
train_detector(model, datasets, cfg, distributed=False, validate=True)
print("Training complete!")
