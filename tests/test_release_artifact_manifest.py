from pathlib import Path


def test_external_artifact_manifest_names_release_assets():
    text = Path("reproducibility/EXTERNAL_ARTIFACTS.md").read_text()

    expected_assets = [
        "clearsar_fast_exact_artifacts_20260601.zip",
        "codetr_v2_best_epoch14.pth.part-",
        "codetr_v1_best_epoch8.pth.part-",
        "codetr_swinl_best_epoch12.pth.part-",
        "codetr_v5_consensus_best_ep4.pth.part-",
        "rfdetr_base_best_ema.pth",
        "rfdetr_large_best_ema.pth",
    ]

    for asset in expected_assets:
        assert asset in text
