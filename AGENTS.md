# Native Unlimited-SVG owner

Keep runtime implementation, Triton kernels, ComfyUI V3 nodes, SVG utilities, conversion scripts, Kaggle notebook, and tests in this package. Do not edit ComfyUI core and do not monkey-patch `comfy.model_detection` or `comfy.supported_models`.

## Architecture and contracts

- ComfyUI V3 `comfy_api.latest` extension (`__init__.py` -> `UnlimitedSVGExtension`, `WEB_DIRECTORY = ./web`):
  - `UnlimitedSVGLoader` (`Load Unlimited-SVG Model`): loads single-file native checkpoints (`hybrid_w4a8`, `quality_w6a8`, `int8_convrot`, `bf16`) with embedded `tokenizer_json`/`config_json`, or raw unconverted `baidu/Unlimited-SVG` BF16 safetensors (auto-fusing QKV and packing MoE banks on load). Registers `models/unlimited_svg/` alongside `models/text_encoders/`.
  - `UnlimitedSVGEncodeImage` (`Encode Image (Unlimited-SVG DeepEncoder)`): exact alpha-on-white + `(127, 127, 127)` gray pad preprocessing, tracks `pad_box`, runs SAM ViT-B (tiled/Triton decomposed 2D rel-pos attention avoiding the 6 GiB bias tensor) + CLIP-L/14 + `MlpProjector`, outputs reusable `SVG_VISION_EMBEDS`.
  - `UnlimitedSVGGenerate` (`Image to SVG (Unlimited-SVG)`): end-to-end or pre-encoded generation with task presets, CUDA-graphed MoE decoding, GPU-indexed fused Triton 6-expert MoE kernel (with `comfy_kitchen` fallback), tiered/INT8-KV split-KV FlashDecoding, lossless SVG speculative decoding (suffix lookup + XML tag-stack/attribute trie), anti-loop guard, XML repair, and automatic `viewBox` un-padding. Outputs native `IO.SVG`, raw `STRING`, and JSON stats (incl. `structure` audit). Best-of-N `candidates` (appended last, default 1): `run_unlimited_svg_candidates` decodes N rollouts after one prefill by rolling the KV index back to `prompt_len` (decode never writes below it); candidate 0 uses the caller's settings, candidate i uses seed+1009·i (T=0.35+ when greedy); the node keeps the best `score_svg_against_image` render (no LPIPS: it downloads weights). Each candidate must equal a standalone run with its settings (test enforces).
  - `UnlimitedSVGPostProcess` (`Clean & Optimize SVG`): un-pad gray letterbox, repair XML, round path coordinates, filter/strip layers.
  - `UnlimitedSVGRasterize` (`Render & Compare SVG`): crisp rasterization to `IMAGE` + `MASK` (via `resvg_py` / `cairosvg` fallback) plus optional visual diff heatmap and SSIM/PSNR score against a reference image.
  - `UnlimitedSVGRegionTrace` (`Region Trace to Master SVG`): traces masked crops at full resolution and composites them into a grouped `<g id="...">` master SVG.
- Numerical and safety contracts:
  - Preserve `use_mla=False` (10-head MHA, `head_dim=128`, split-half RoPE `theta=10000.0`, `rms_norm_eps=1e-6`, `softmax` FP32 greedy top-6 MoE routing, `norm_topk_prob=False`, `routed_scaling_factor=1.0`).
  - Zero-padded routed MoE `down_proj` (`K=896 -> 1024`) uses orthogonal ConvRot-256 (`W4A8`/`W6A8`/`INT8`) and zero-pads the SwiGLU output `896 -> 1024` at runtime for exact mathematical equivalence.
  - Keep routers (`mlp.gate.weight`), RMSNorms, LayerNorms, `projector`, `image_newline`, `view_seperator`, SAM convs (`patch_embed`, `neck`, `net_2`, `net_3`), `pos_embed`, and `rel_pos_h/w` at source precision (BF16/FP32).
  - Do not add `torch.no_grad`/`torch.inference_mode` wrappers in model modules, `einops`, persistent model-owned tensor caches, or outbound runtime network calls.
  - Memory is ComfyUI's: two `CoreModelPatcher` roots from one checkpoint (vision = `VISION_PREFIXES` in `loader.py`, decoder = the rest), made resident only via `UnlimitedSVGHandle.load_vision`/`load_decoder` (`mm.load_models_gpu` with `estimate_*_memory` budgets) and left tracked after a node. No `.to(device)` moves, `empty_cache`, `mem_get_info` or offload helpers in `unlimited_svg/` (a test enforces this). Kernels take device weights from the cast context (`_cast_bank`, `CastBiasWeightContext`), never `module.weight`.
  - CUDA graphs: whole-model `_GraphBucket` (one pinned `_host_step` H2D copy per step: KV index + tokens) when `decoder_weights_static()`, or under dynamic VRAM when `UnlimitedSVGHandle.decoder_fits_vram()` passes and `_pin_resident_decoder` pins every `_v` module via `comfy.model_prefetch.pin_modules` (residency checked per module; always `cleanup_prefetched_modules` after). Otherwise width-1 decode uses core per-layer graphs (`get_dynamic_vram__units`, `forward_decoder(prefetch=, graph_io=)`, one `malloc_graph_begin/end` per step, `cleanup_prefetch_queues` on KV growth and at the end). Never attempt the pin without the fit gate: a failed pin pages the decoder out. The gate is sized for the starting KV tier (`INITIAL_KV_NEW_TOKENS`); on KV-growth OOM while pinned the engine calls `release_pin` and switches to the per-layer path mid-run.
  - Live preview: `UnlimitedSVGGenerate` hands `live_preview.LiveSVGStream` to the engine as `token_callback` (called every `_PBAR_BATCH_TOKENS`, read-only); it sends throttled UTF-8-clean text deltas as `unlimited_svg.stream` events (`start`/`delta`/`done`) to `PromptServer.client_id` only. Repair, letterbox crop and rendering live in `web/unlimited_svg_live.js` (`<img>` only, no new serialized widgets). MoE banks are not `comfy_gemv_optimized` while the Triton MoE kernel is selected: it reads the canonical bank layout.
  - Keep `notebooks/kaggle_quantize_unlimited_svg.ipynb` embedded `quantize_unlimited_svg.py` byte-identical to `scripts/quantize_unlimited_svg.py`.

## Checks

Run CPU and CUDA synthetic contract tests with the ComfyUI Python interpreter (no model downloads):

```bash
PYTHONPATH=../.. python -m unittest discover -s tests -v
```

Keep private workstation paths, secrets, and machine-tied benchmarks out of published files.
