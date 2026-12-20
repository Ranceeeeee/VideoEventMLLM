# Video Event MLLM checkpoints

`manifest.json` maps each inference variant to a merger, a shared gate and a PEFT adapter directory. Paths are relative to the model root, which is `artifacts/model` when using [fetch.py](../fetch.py). A null field disables that component. The complete model archive holds 32 checkpoint files totaling 14,866,807,514 bytes. The source distribution includes the manifest and verifier. Model binaries are distributed separately.

## Choose a bundle

Replace `3B` with `7B` to use the larger model. For each variant, use the matching Qwen2.5-VL-Instruct base model. The native RGB baseline uses the base model directly.

| Manifest key | Merger | Exposure gate | Language adapter |
| --- | --- | --- | --- |
| `paper/3B` | KL Strong | Original | Original mixed |
| `seed43/3B` | KL Strong, seed 43 | Seed 43 | Mixed, seed 43 |
| `rgb_lora/3B` | None | None | Matched RGB-only |
| `ablations/no_temporal/3B` | Stage 1 | Original | Retrained without temporal alignment |
| `ablations/no_gate/3B` | KL Strong | None | Retrained without the gate |
| `ablations/no_lora/3B` | KL Strong | Original | None |

The two scales in each training run share one gate fitted using the 3B Stage 1 and KL Medium models. The two hashes stored in the gate checkpoint identify those training inputs. The manifest records the actual inference combinations. The auxiliary `3B/kl_medium.pt` and both `stage1.pt` files support intermediate checks and reproduction.

The original run used seed 42 for Stage 1, temporal alignment and LoRA, 20261008 for gate fitting, and 20261013 for the mixed-task schedule. The second run used 43 for those stages and kept dataset selection fixed at 42. Both runs use the final 1,500-step adapters.

## Verify downloaded files

From the project root, inspect the index, verify a single inference bundle or verify the complete archive, respectively.

```sh
python checkpoints/verify.py --manifest-only
python checkpoints/verify.py --root artifacts/model --variant paper/3B
python checkpoints/verify.py --root artifacts/model
```

For a separate weights directory, pass its path to `--root`. Place the `paper`, `seed43`, `ablations` and `rgb_lora` folders directly under that directory. Use regular files for downloaded artifacts. The verifier checks file lengths and SHA-256 against the index bundled with the source.

## Load the weights

Pass `--weights artifacts/model/paper` for `--arm ours`, `--arm rgb_lora`, `--arm no_temporal`, `--arm no_gate` or `--arm no_lora` in DSEC inference. Use `--weights artifacts/model/seed43 --arm ours` for the second training seed. The minimal DSEC downloads cover only the paper's main model for the requested scale. For ablations and seed 43, use the [complete download](../docs/ASSETS.md).

Merger files contain PyTorch state dictionaries. Gate files wrap the parameters in `state_dict`. Load both using `torch.load(path, map_location="cpu", weights_only=True)` and strict state-dictionary loading. For each adapter, keep `adapter_model.safetensors` and `adapter_config.json` together. Load the matching Qwen base explicitly with PEFT. The adapter metadata uses the portable Qwen model ID. Its rank is 128 and its alpha is 64.

Original weight bytes are preserved. PEFT also serialized 192 visual adapter tensors per bundle. The visual LoRA B matrices were checked to be zero, so their update is zero. Training and inference use the language adaptation. The base Qwen models, DINOv2 ViT-B/14 and initial EventMLLM models are external dependencies.
