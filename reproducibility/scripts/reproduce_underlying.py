#!/usr/bin/env python3
import argparse
import shutil
import subprocess
from pathlib import Path


def run(cmd):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], check=True)


def copy_config(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clearsar-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--v5-test-dir", type=Path)
    p.add_argument("--v5-glob-pattern", default="*.png")
    p.add_argument("--v5-image-id-mode", choices=["plain", "test_prefix"], default="plain")
    p.add_argument("--skip-codetr", action="store_true")
    p.add_argument("--skip-rfdetr", action="store_true")
    args = p.parse_args()

    root = args.clearsar_dir
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    codetr_repo = Path("/opt/Co-DETR")

    copy_config(root / "reproducibility/models/codetr_v2/co_detr_clearsar_v2.py", codetr_repo / "co_detr_clearsar_v2.py")
    copy_config(root / "reproducibility/configs/co_detr_clearsar_swinl.py", codetr_repo / "co_detr_clearsar_swinl.py")
    copy_config(root / "reproducibility/models/codetr_v5_consensus/pseudo_consensus_v5.py", codetr_repo / "pseudo_consensus_v5.py")

    if not args.skip_codetr:
        codetr_cmd = ["/opt/clearsar-repro/scripts/clearsar-repro", "codetr-infer"]
        test_dir = root / "data/images/test"

        for name, checkpoint, config in [
            ("submission_codetr_v2_tta.json", root / "weights/codetr_v2_best_epoch14.pth", codetr_repo / "co_detr_clearsar_v2.py"),
            ("submission_codetr_v1_tta.json", root / "weights/codetr_v1_best_epoch8.pth", codetr_repo / "projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py"),
            ("submission_codetr_swinl_tta.json", root / "weights/codetr_swinl_best_epoch12.pth", codetr_repo / "co_detr_clearsar_swinl.py"),
        ]:
            run(codetr_cmd + ["--config", config, "--checkpoint", checkpoint, "--test-dir", test_dir, "--output", out / name, "--image-id-mode", "plain"])

        v5_test_dir = args.v5_test_dir or test_dir
        run(codetr_cmd + [
            "--config", codetr_repo / "pseudo_consensus_v5.py",
            "--checkpoint", root / "weights/codetr_v5_consensus_best_ep4.pth",
            "--test-dir", v5_test_dir,
            "--glob-pattern", args.v5_glob_pattern,
            "--output", out / "submission_v5_tta.json",
            "--image-id-mode", args.v5_image_id_mode,
        ])

    if not args.skip_rfdetr:
        rfdetr_cmd = ["/opt/clearsar-repro/scripts/clearsar-repro", "rfdetr-infer"]
        test_dir = root / "data/images/test"
        run(rfdetr_cmd + ["--model", "base", "--weights", root / "weights/rfdetr_base_best_ema.pth", "--test-dir", test_dir, "--output", out / "submission_rfdetr_tta.json"])
        run(rfdetr_cmd + ["--model", "large", "--weights", root / "weights/rfdetr_large_best_ema.pth", "--test-dir", test_dir, "--output", out / "submission_rfdetr_large_tta.json"])

    run([
        "/opt/clearsar-repro/scripts/clearsar-repro",
        "reproduce-final",
        "--input-dir", out,
        "--output-dir", out / "final",
        "--compare-json", root / "submission_super_ensemble_v2_xyxy_round.json",
        "--compare-zip", root / "submission_super_ensemble_v2_xyxy_round.zip",
    ])


if __name__ == "__main__":
    main()
