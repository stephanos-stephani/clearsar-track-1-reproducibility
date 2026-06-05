_base_ = ['projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py']

# Override ALL heads to num_classes=1 to match fold3 checkpoint
num_dec_layer = 6
lambda_2 = 2.0

model = dict(
    query_head=dict(num_classes=1),
    roi_head=[dict(
        type='CoStandardRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32, 64],
            finest_scale=56),
        bbox_head=dict(
            type='ConvFCBBoxHead',
            num_shared_convs=4,
            num_shared_fcs=1,
            in_channels=256,
            conv_out_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=1,
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0., 0., 0., 0.],
                target_stds=[0.05, 0.05, 0.1, 0.1]),
            reg_class_agnostic=True,
            reg_decoded_bbox=True,
            norm_cfg=dict(type='GN', num_groups=32),
            loss_cls=dict(
                type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0*num_dec_layer*lambda_2),
            loss_bbox=dict(type='GIoULoss', loss_weight=10.0*num_dec_layer*lambda_2)))],
    bbox_head=[dict(
        type='CoATSSHead',
        num_classes=1,
        in_channels=256,
        stacked_convs=1,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            ratios=[1.0],
            octave_base_scale=8,
            scales_per_octave=1,
            strides=[4, 8, 16, 32, 64, 128]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0., 0., 0., 0.],
            target_stds=[0.1, 0.1, 0.2, 0.2]),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0*num_dec_layer*lambda_2),
        loss_bbox=dict(type='GIoULoss', loss_weight=2.0*num_dec_layer*lambda_2),
        loss_centerness=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0*num_dec_layer*lambda_2))],
)

# Dataset
dataset_type = 'CocoDataset'
classes = ('RFI',)
data_root = '/workspace/clearsar_data/'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', flip_ratio=[0.5, 0.5], direction=['horizontal', 'vertical']),
    dict(
        type='AutoAugment',
        policies=[
            [dict(type='Resize',
                  img_scale=[(480, 1024), (512, 1024), (544, 1024), (576, 1024),
                             (608, 1024), (640, 1024), (672, 1024), (704, 1024),
                             (736, 1024), (768, 1024), (800, 1024)],
                  multiscale_mode='value', keep_ratio=True)],
            [dict(type='Resize',
                  img_scale=[(400, 1024), (500, 1024), (600, 1024)],
                  multiscale_mode='value', keep_ratio=True),
             dict(type='RandomCrop', crop_type='absolute_range',
                  crop_size=(384, 600), allow_negative_crop=True),
             dict(type='Resize',
                  img_scale=[(480, 1024), (512, 1024), (544, 1024), (576, 1024),
                             (608, 1024), (640, 1024), (672, 1024), (704, 1024),
                             (736, 1024), (768, 1024), (800, 1024)],
                  multiscale_mode='value', override=True, keep_ratio=True)]
        ]),
    dict(type='PhotoMetricDistortion',
         brightness_delta=32, contrast_range=(0.5, 1.5),
         saturation_range=(0.5, 1.5), hue_delta=18),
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

# Train on CONSENSUS pseudo-labeled data (5-fold WBF, >=3/5 vote threshold)
# Validate on fold0 val set
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        classes=classes,
        ann_file=data_root + 'train_plus_consensus_pseudo.json',
        img_prefix=data_root + 'all_images/',
        filter_empty_gt=False,
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        classes=classes,
        ann_file=data_root + 'fold_0_val.json',
        img_prefix=data_root + 'train_images/',
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        classes=classes,
        ann_file=data_root + 'fold_0_val.json',
        img_prefix=data_root + 'train_images/',
        pipeline=test_pipeline))

runner = dict(type='EpochBasedRunner', max_epochs=8)

# Fine-tuning: lower LR, cosine schedule
# Using 2e-6 (even lower than v4's 5e-6) to be gentler with pseudo-labels
lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    min_lr=1e-7,
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001)

optimizer = dict(
    type='AdamW',
    lr=2e-6,
    weight_decay=0.01,
    constructor='LayerDecayOptimizerConstructor',
    paramwise_cfg=dict(
        num_layers=24, layer_decay_rate=0.8))

evaluation = dict(interval=1, metric='bbox', save_best='bbox_mAP')
checkpoint_config = dict(interval=1, max_keep_ckpts=3)

# Fine-tune from fold3 best (0.493 mAP)
load_from = '/workspace/fold3_best.pth'
work_dir = '/workspace/codetr_pseudo_v5_output'

log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook')])

seed = 42
