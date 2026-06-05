_base_ = ['projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py']

# Only override num_classes - keep everything else from base
model = dict(
    query_head=dict(num_classes=1),
)

# Dataset
dataset_type = 'CocoDataset'
classes = ('RFI',)
data_root = '/workspace/'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(
        type='AutoAugment',
        policies=[
            [dict(type='Resize',
                  img_scale=[(480, 1024), (512, 1024), (544, 1024), (576, 1024),
                             (608, 1024), (640, 1024), (672, 1024), (704, 1024),
                             (736, 1024), (768, 1024)],
                  multiscale_mode='value', keep_ratio=True)],
            [dict(type='Resize',
                  img_scale=[(400, 1024), (500, 1024), (600, 1024)],
                  multiscale_mode='value', keep_ratio=True),
             dict(type='RandomCrop', crop_type='absolute_range',
                  crop_size=(384, 600), allow_negative_crop=True),
             dict(type='Resize',
                  img_scale=[(480, 1024), (512, 1024), (544, 1024), (576, 1024),
                             (608, 1024), (640, 1024), (672, 1024), (704, 1024),
                             (736, 1024), (768, 1024)],
                  multiscale_mode='value', override=True, keep_ratio=True)]
        ]),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels'])
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 768),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        classes=classes,
        ann_file=data_root + 'v2_dataset/coco/train.json',
        img_prefix=data_root + 'v2_dataset/images/train/',
        filter_empty_gt=False,
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        classes=classes,
        ann_file=data_root + 'v2_dataset/coco/val.json',
        img_prefix=data_root + 'v2_dataset/images/val/',
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        classes=classes,
        ann_file=data_root + 'v2_dataset/coco/val.json',
        img_prefix=data_root + 'v2_dataset/images/val/',
        pipeline=test_pipeline))

runner = dict(type='EpochBasedRunner', max_epochs=24)

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[16, 22])

optimizer = dict(
    type='AdamW',
    lr=1e-5,
    weight_decay=0.01,
    constructor='LayerDecayOptimizerConstructor',
    paramwise_cfg=dict(
        num_layers=24, layer_decay_rate=0.8))

evaluation = dict(interval=1, metric='bbox', save_best='bbox_mAP')
checkpoint_config = dict(interval=1, max_keep_ckpts=5)

load_from = '/workspace/co_detr_vit_l_coco.pth'
work_dir = '/workspace/codetr_v2_output'

log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook')])
