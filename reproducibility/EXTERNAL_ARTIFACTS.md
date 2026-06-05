# Release Artifact Manifest

The source code and documentation are tracked in git. The files below are
expected beside the repo when running the fast or full reproduction commands,
but are not stored directly in git because they are generated predictions,
submitted outputs, challenge data, or large model checkpoints.

Paths are relative to the mounted ClearSAR project root, the directory passed
to Docker as `/clearsar`.

## GitHub Release Assets

Release `clearsar-repro-v0.1` on this GitHub repository is the artifact holding
area for this package. The source stays in git; large predictions, submitted
outputs, and checkpoints are attached to the release.

Expected release assets:

| Release asset | Contents | Size bytes | SHA-256 |
| --- | --- | ---: | --- |
| `clearsar_fast_exact_artifacts_20260601.zip` | six saved contributor JSONs plus final submitted JSON/ZIP | 101,162,063 | `7ebb507b24384ef325cd6b1cc75b0f0c157d0bec44cdcaf7381215a850a09297` |
| `rfdetr_base_best_ema.pth` | RF-DETR Base checkpoint | 368,692,667 | `39d449f00d3a2ed15d939c7110719a5715f41b9fda120fb313fced5d5c749d7d` |
| `rfdetr_large_best_ema.pth` | RF-DETR Large checkpoint | 404,046,101 | `cf1825469547fd2608c7a4dc4c6e8f1bf8451b356608dc31865ef2d870d66f1d` |
| `codetr_v2_best_epoch14.pth.part-*` | split Co-DETR v2 checkpoint | 5,851,686,192 total | `02d5180e9f09153b03c8dc454fa6fc7a0849b645c6d11c395f0b641d512f2f0b` after reassembly |
| `codetr_v1_best_epoch8.pth.part-*` | split Co-DETR v1 checkpoint | 5,851,686,192 total | `a88a5eff8ef60933643b4616bbad05a8513612a14106c7bcc59f61a82cc2cab7` after reassembly |
| `codetr_swinl_best_epoch12.pth.part-*` | split Co-DETR Swin-L checkpoint | 3,764,703,525 total | `fbe21d85efd390ac9a3021374a519af10e2bb8c9e85aeb7d9a4e0aa6deec7707` after reassembly |
| `codetr_v5_consensus_best_ep4.pth.part-*` | split Co-DETR v5 consensus checkpoint | 5,851,706,099 total | `6995ff6cd10c32c0ecf4da965550816d8aa03a1f7b440c58b35b26e707f2654d` after reassembly |

The Co-DETR checkpoints are split because GitHub Release assets have practical
per-file upload limits. Reassemble them in filename order:

```bash
cat codetr_v2_best_epoch14.pth.part-* > weights/codetr_v2_best_epoch14.pth
cat codetr_v1_best_epoch8.pth.part-* > weights/codetr_v1_best_epoch8.pth
cat codetr_swinl_best_epoch12.pth.part-* > weights/codetr_swinl_best_epoch12.pth
cat codetr_v5_consensus_best_ep4.pth.part-* > weights/codetr_v5_consensus_best_ep4.pth
shasum -a 256 weights/codetr_v2_best_epoch14.pth \
  weights/codetr_v1_best_epoch8.pth \
  weights/codetr_swinl_best_epoch12.pth \
  weights/codetr_v5_consensus_best_ep4.pth
```

Uploaded split-part sizes:

| Split asset | Size bytes |
| --- | ---: |
| `codetr_v2_best_epoch14.pth.part-aa` | 1,992,294,400 |
| `codetr_v2_best_epoch14.pth.part-ab` | 1,992,294,400 |
| `codetr_v2_best_epoch14.pth.part-ac` | 1,867,097,392 |
| `codetr_v1_best_epoch8.pth.part-aa` | 1,992,294,400 |
| `codetr_v1_best_epoch8.pth.part-ab` | 1,992,294,400 |
| `codetr_v1_best_epoch8.pth.part-ac` | 1,867,097,392 |
| `codetr_swinl_best_epoch12.pth.part-aa` | 1,992,294,400 |
| `codetr_swinl_best_epoch12.pth.part-ab` | 1,772,409,125 |
| `codetr_v5_consensus_best_ep4.pth.part-aa` | 1,992,294,400 |
| `codetr_v5_consensus_best_ep4.pth.part-ab` | 1,992,294,400 |
| `codetr_v5_consensus_best_ep4.pth.part-ac` | 1,867,117,299 |

## Required For Fast Final Reproduction

| Path | Size bytes | SHA-256 |
| --- | ---: | --- |
| `submission_codetr_v2_tta.json` | 21,929,367 | `88bca1c16b5111190422f0133e0c5db51ce43b4174d92bb848462378d904f0f0` |
| `submission_codetr_v1_tta.json` | 82,012,177 | `7803f9d57dce7daf7f5a3e5b25e6a2458b8d4c18c09b60fad000ca609ecbf6e1` |
| `submission_codetr_swinl_tta.json` | 25,771,617 | `0c960ca232b6ee6cbf7591c3a651aafd7cb9762dcaae1dcf47e4da1f89231631` |
| `submission_rfdetr_large_tta.json` | 64,944,228 | `c775856884e4dfe316b8be98656e095fcbbc6050c7a1f0ad5ebf9da338d9fef7` |
| `submission_rfdetr_tta.json` | 31,063,857 | `96f2672ba634d6dc81ab01c2befe729f1bd32b27b8f3929cbd38439ccec6c967` |
| `submission_v5_tta.json` | 18,997,619 | `3119c4d7df9eac96b65be0841eadc05c4a41498b5cccef1bdeec97ab2248af29` |
| `submission_super_ensemble_v2_xyxy_round.json` | 102,293,993 | `faae57b601a3638033b4a3f2a0a59935b5bd11095b3b0633bf267ba3127b17ee` |
| `submission_super_ensemble_v2_xyxy_round.zip` | 19,049,427 | `a533e338fccc9671dbc7667ccfdc6f64e4dd0637ee341a6edabaf482d18cbfe2` |

The fast reproduction also writes an intermediate
`submission_super_ensemble_v2.json`. The expected intermediate hash is:

| Path | Size bytes | SHA-256 |
| --- | ---: | --- |
| `submission_super_ensemble_v2.json` | 165,085,472 | `ac03944e93813e742f185ea912fb142069c9fbc547e62abe4fb051c6d9e5dde9` |

## Required For Full Checkpoint-To-Prediction Reproduction

| Path | Size bytes | SHA-256 |
| --- | ---: | --- |
| `weights/codetr_v2_best_epoch14.pth` | 5,851,686,192 | `02d5180e9f09153b03c8dc454fa6fc7a0849b645c6d11c395f0b641d512f2f0b` |
| `weights/codetr_v1_best_epoch8.pth` | 5,851,686,192 | `a88a5eff8ef60933643b4616bbad05a8513612a14106c7bcc59f61a82cc2cab7` |
| `weights/codetr_swinl_best_epoch12.pth` | 3,764,703,525 | `fbe21d85efd390ac9a3021374a519af10e2bb8c9e85aeb7d9a4e0aa6deec7707` |
| `weights/codetr_v5_consensus_best_ep4.pth` | 5,851,706,099 | `6995ff6cd10c32c0ecf4da965550816d8aa03a1f7b440c58b35b26e707f2654d` |
| `weights/rfdetr_base_best_ema.pth` | 368,692,667 | `39d449f00d3a2ed15d939c7110719a5715f41b9fda120fb313fced5d5c749d7d` |
| `weights/rfdetr_large_best_ema.pth` | 404,046,101 | `cf1825469547fd2608c7a4dc4c6e8f1bf8451b356608dc31865ef2d870d66f1d` |

The full route also requires the 786 final test images under
`data/images/test/*.png`. ClearSAR challenge imagery is not included in this
repository or its release assets; mount it separately at runtime. If using a v5
asset bundle with `test_123.png` names, also provide `data/all_images` and pass
the v5 override flags documented in `README.md`.

## Verify An Asset Bundle

```bash
shasum -a 256 \
  submission_codetr_v2_tta.json \
  submission_codetr_v1_tta.json \
  submission_codetr_swinl_tta.json \
  submission_rfdetr_large_tta.json \
  submission_rfdetr_tta.json \
  submission_v5_tta.json \
  submission_super_ensemble_v2_xyxy_round.json \
  submission_super_ensemble_v2_xyxy_round.zip \
  weights/codetr_v2_best_epoch14.pth \
  weights/codetr_v1_best_epoch8.pth \
  weights/codetr_swinl_best_epoch12.pth \
  weights/codetr_v5_consensus_best_ep4.pth \
  weights/rfdetr_base_best_ema.pth \
  weights/rfdetr_large_best_ema.pth
```

The values above document the artifacts used during packaging and validation.
