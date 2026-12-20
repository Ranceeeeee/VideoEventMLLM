# External dependencies

Place trusted local copies of the original models under this folder. A run can also select a separate folder with `--external`. The source archive includes the relative paths and SHA-256 values of the 187 reference files in [sha256.json](sha256.json). Run `python external/verify.py --root external` from the project root before training.

```text
external/
  qwen/3B/                         Qwen2.5-VL-3B-Instruct, processor and model shards
  qwen/7B/                         Qwen2.5-VL-7B-Instruct, processor and model shards
  dinov2/repo/                     DINOv2 source tree with hubconf.py
  dinov2/dinov2_vitb14_pretrain.pth
  eventmllm/3B/best.pt             Original 3B merger initialization
  eventmllm/7B/best.pt             Original 7B merger initialization
```

The native baseline and the RGB-only adapter require only the matching Qwen files. Fused inference adds DINOv2 ViT-B/14. Training from Stage 1 also requires the original EventMLLM merger for that scale. Load only a reviewed DINOv2 tree as PyTorch Hub executes its local Python files. The loader runs offline. It does not download third-party materials.

For a partial installation, use `--scale 3B` or `--scale 7B` and `--mode native` or `--mode ours`. The full reference comparison includes supporting files such as model cards. Examine any mismatches before claiming equivalence.
