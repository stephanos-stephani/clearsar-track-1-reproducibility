"""
RF-DETR training for ClearSAR RFI detection.
Uses DINOv2 backbone — expected to significantly outperform YOLO on mAP50-95.

Memory-optimized for 24GB Mac mini M4:
- batch_size=2, grad_accum=8 (effective batch 16)
- gradient_checkpointing=True to reduce VRAM
- multi_scale=False to avoid 840px+ resolutions
- num_workers=0 to save memory
"""
if __name__ == "__main__":
    from rfdetr import RFDETRBase

    model = RFDETRBase()

    model.train(
        dataset_dir="/path/to/clearsar/rfdetr_dataset",
        dataset_file="yolo",
        epochs=100,
        batch_size=2,
        grad_accum_steps=8,  # effective batch size 16
        lr=1e-4,
        lr_encoder=1.5e-4,
        device="mps",
        output_dir="/path/to/clearsar/runs/rfdetr_large",
        checkpoint_interval=10,
        use_ema=True,
        multi_scale=False,        # stay at 560px, avoid 840px OOM
        expanded_scales=False,
        early_stopping=True,
        early_stopping_patience=15,
        warmup_epochs=3.0,
        class_names=["RFI"],
        progress_bar=True,
        tensorboard=False,
        num_workers=0,
        gradient_checkpointing=True,  # trade compute for memory
    )
