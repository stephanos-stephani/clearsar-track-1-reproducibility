_base_ = ["projects/configs/co_dino/co_dino_5scale_swin_large_1x_coco.py"]

model = dict(query_head=dict(num_classes=1))

dataset_type = "CocoDataset"
classes = ("RFI",)
data_root = "/workspace/clearsar_data/"

img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(
        type="MultiScaleFlipAug",
        img_scale=(1024, 768),
        flip=False,
        transforms=[
            dict(type="Resize", keep_ratio=True),
            dict(type="RandomFlip"),
            dict(type="Normalize", **img_norm_cfg),
            dict(type="Pad", size_divisor=32),
            dict(type="ImageToTensor", keys=["img"]),
            dict(type="Collect", keys=["img"]),
        ],
    ),
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(type=dataset_type, classes=classes, ann_file=data_root + "fold_0_train.json", img_prefix=data_root + "train_images/", pipeline=test_pipeline),
    val=dict(type=dataset_type, classes=classes, ann_file=data_root + "fold_0_val.json", img_prefix=data_root + "train_images/", pipeline=test_pipeline),
    test=dict(type=dataset_type, classes=classes, ann_file=data_root + "fold_0_val.json", img_prefix=data_root + "train_images/", pipeline=test_pipeline),
)

seed = 42

