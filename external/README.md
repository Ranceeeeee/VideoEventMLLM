# External models

[Download the pinned snapshots](../docs/ASSETS.md#provide-the-external-models) under their upstream terms. The code loads local files offline. Preserve the tokenizer, chat template and processor alongside the Qwen shards.

| Path under `external/` | Used by |
| --- | --- |
| `qwen/{3B,7B}/` | All models, matching scale |
| `dinov2/repo/hubconf.py` and its source tree | Fused models and image training |
| `dinov2/dinov2_vitb14_pretrain.pth` | DINOv2 ViT-B/14 |
| `eventmllm/{3B,7B}/best.pt` | [Original Stage 1 initialization](../docs/ASSETS.md#a-before-warm-start--image-mlp) |

## Check the installation

Choose one of these checks from the project root. The complete check matches [187 files](sha256.json), including the DINOv2 source code executed by PyTorch Hub. For another location, set `--root` here and `--external` on the runner.

```sh
python external/verify.py --mode native --scale 3B   # Qwen only
python external/verify.py --mode ours --scale 7B     # Qwen and DINOv2
python external/verify.py --mode ours                # Both scales, fresh image training
python external/verify.py                            # Both scales and original image MLPs
```
