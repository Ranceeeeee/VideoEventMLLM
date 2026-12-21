# Checkpoints

[Download options](../docs/ASSETS.md#choose-a-download) · [Inference commands](../docs/INFERENCE.md) · [Training](../video_event/TRAINING.md)

The [manifest](manifest.json) maps 32 files to the released configurations. Keep `adapter_config.json` with `adapter_model.safetensors` in each LoRA directory. Select the matching Qwen base separately.

## Inference

Use `--scale 3B` or `--scale 7B`. For DSEC choose `dsec-3b` or `dsec-7b` for the paper model and `dsec-all` for every row.

| `--arm` | `--weights` | Visual path | Language adapter |
| --- | --- | --- | --- |
| `native` | Omit | RGB | None |
| `ours` | `artifacts/model/paper` | Strong + gate | Mixed |
| `ours` | `artifacts/model/seed43` | Seed 43 Strong + gate | Seed 43 mixed |
| `rgb_lora` | `artifacts/model/paper` | RGB | RGB-only |
| `no_temporal` | `artifacts/model/paper` | Stage 1 + gate | Retrained without temporal alignment |
| `no_gate` | `artifacts/model/paper` | Strong | Retrained without gate |
| `no_lora` | `artifacts/model/paper` | Strong + gate | None |

The loader resolves the sibling `ablations/` and `rgb_lora/` folders automatically. For new training runs, pass `--arm ours --weights runs/full42/weights` and preserve each scale's `export.json`.

## Training

- [Single-frame MLPs](../single_frame/README.md) initialize Stage 1. The original files come from EventMLLM.
- [Gate fitting](../video_event/TRAINING.md#inspect-individual-stages) uses `3B/stage1.pt` and `3B/kl_medium.pt` from one run. Both scales share `shared/exposure_gate.pt`.
- LoRA training and fused inference use `<scale>/kl_strong.pt` and the shared gate. For new experiments you can [reuse a released gate](../video_event/TRAINING.md#reuse-a-released-gate).

## Verify

Check the index, a single bundle or all downloaded weights, respectively.

```sh
python checkpoints/verify.py --manifest-only
python checkpoints/verify.py --root artifacts/model --variant paper/3B
python checkpoints/verify.py --root artifacts/model
```

The original PEFT exports retain 192 visual adapter tensors per bundle. Their LoRA B matrices are zero, so only the language update contributes.
