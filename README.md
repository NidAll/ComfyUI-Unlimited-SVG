# ComfyUI-Unlimited-SVG

Native, high-speed ComfyUI V3 custom node pack for **Baidu Unlimited-SVG** (`baidu/Unlimited-SVG`, MIT license) — converting raster images (CAD drawings, technical diagrams, charts, UI mockups, icons, illustrations, and photos) into structured, editable SVG code.

## Key Optimizations

- **Comfy-Kitchen Native Quantization (`W4A8` / `W6A8` / `INT8 ConvRot-256`)**:
  - Four self-contained single-file checkpoint formats (embedded `tokenizer_json` and `config_json`, fused `qkv_proj` and `gate_up_proj`, packed 3D `MoEExperts` banks) plus automatic loading of unconverted `baidu/Unlimited-SVG` BF16 checkpoints.
  - Zero-pads routed MoE `down_proj` (`K=896 -> 1024`) offline for mathematically exact orthogonal ConvRot-256 outlier smoothing and `comfy_kitchen` compatibility.
  - **Hybrid W4A8 (~2.35 GB)** needs about **1.8 GB of VRAM** for the whole 2.93B decoder, so it stays fully resident on 4 GB GPUs; ComfyUI decides where `embed_tokens` lives and decode gathers rows on the host when the table is not resident.
- **Native ComfyUI Memory Management**:
  - The DeepEncoder and the decoder are two ComfyUI-managed models (`ModelPatcher` / dynamic VRAM) loaded with `load_models_gpu` and a budget for the KV cache and activations. ComfyUI frees other models before they run and can evict them afterwards, so the next model in a workflow does not OOM. The pack never moves weights by hand.
  - If growing the KV cache runs out of memory, ComfyUI is asked to free room once; a pinned decoder (see below) is then unpinned so its weights can page out, and decoding continues on the per-layer path. Only if that still fails does decoding stop cleanly with `stopped_reason: "out_of_memory"` and a repaired partial SVG.
- **Zero-Sync GPU-Indexed Triton MoE Decode + CUDA Graphs**:
  - Eliminates blocking `.cpu()` routing synchronizations and per-expert Python dispatch across all 11 MoE layers (6 active experts/layer). Expert banks come from ComfyUI's cast context, so the kernel also runs when weights are paged or offloaded.
  - The whole 12-layer decoder + `lm_head` is captured as one CUDA graph per decode width (`M=1..4`) whenever its weights stay put: with a fully loaded classic patcher, and under ComfyUI's dynamic VRAM when ComfyUI reports room for the decoder plus the starting KV tier (the decoder is then pinned through ComfyUI's prefetch API for the run and unpinned afterwards). Each graph step takes its inputs from one pinned host-to-device copy.
  - When the decoder does not fit under dynamic VRAM (for example `int8_convrot` on 4 GB), single-token steps use ComfyUI's per-layer CUDA graphs instead, re-captured whenever a layer's weights move; verify steps run eagerly and layers that do not fit stream their weights.
  - W4A8 and W6A8 MoE GEMV tiles are tuned per decode width; the int8 products are exact, so tiling never changes the output. The pinned whole-model graphs, single-copy graph inputs and loop guard apply to every checkpoint, so `quality_w6a8`, `int8_convrot` and `bf16` get the whole-graph path on GPUs with room for them.
- **Live SVG Preview**:
  - *Image to SVG* draws the SVG inside the node while it generates: the node streams the decoded text over ComfyUI's websocket to the tab that queued the run, and the pack's frontend extension (`web/`) closes open tags, crops the letterbox and renders it. The final SVG replaces the partial one when the run ends.
  - Rendered through an `<img>`, so scripts or external references in model output never run. The decode loop only pays for an incremental tokenizer decode a few times per second. Turn it off under *Settings > Unlimited-SVG > Live preview*. API runs without a client id send nothing.
- **Lossless SVG Speculative Decoding**:
  - Draft-model-free rolling suffix lookup + XML tag-stack / SVG attribute trie predicts repeating SVG markup (`<path d="M`, `fill="#`, `stroke-width="`, `</g>`) and verifies `M=2..8` tokens per GPU step with 100% lossless greedy/sampled equivalence.
- **Fixes the 6 GiB SAM Global Attention OOM**:
  - Replaces upstream's materialized `(1, 12, 16384, 16384)` relative-position bias tensor at `2048×2048` with fused Triton FlashAttention / Q-tiled SDPA (`< 50 MiB`), and lets ComfyUI evict the 401M vision tower when the decoder needs its room.
- **Tiered INT8 / FP8 / BF16 Split-KV FlashDecoding (`head_dim=128`)**:
  - Grows KV capacity dynamically (`4K -> 8K -> 16K -> 32K`) and supports INT8/FP8 KV quantization to halve 32K KV VRAM and long-context bandwidth.

## Nodes

- **Load Unlimited-SVG Model** (`UnlimitedSVGLoader`) — Loads single-file native checkpoints from `ComfyUI/models/unlimited_svg/` (or `text_encoders/`) with configurable KV cache dtype and MoE backend. `device_strategy`: `full_gpu` forces a full load, `keep_vision_loaded` keeps the DeepEncoder resident while decoding (faster repeated encodes), and the other values let ComfyUI decide placement.
- **Encode Image (Unlimited-SVG DeepEncoder)** (`UnlimitedSVGEncodeImage`) — Runs DeepEncoder once and caches visual embeddings + exact `pad_box` for fast temperature/seed sweeps.
- **Image to SVG (Unlimited-SVG)** (`UnlimitedSVGGenerate`) — Task presets (`technical_cad_chart`, `ui_icon_logo`, `illustration_anime`, `natural_photo_scene`, `custom`), lossless SVG speculative decoding, anti-loop watchdog, XML repair (truncation, duplicate attributes, bare `&`, dangling gradient references, repeated loop elements), optional Best-of-N `candidates` that share one prefill and keep the render that best matches the input (needs `resvg-py` or `cairosvg`), and automatic gray-letterbox `viewBox` un-padding. Outputs ComfyUI's native `SVG` type (plugs straight into built-in **Save SVG**).
- **Clean & Optimize SVG** (`UnlimitedSVGPostProcess`) — Repairs XML, strips gray canvas rects, rounds float precision, and filters elements (`all`, `paths_only`, `text_only`).
- **Render & Compare SVG** (`UnlimitedSVGRasterize`) — Rasterizes SVG to crisp `IMAGE` + `MASK` (`resvg-py` or `cairosvg`) and optionally computes PSNR/SSIM + visual diff heatmap against a reference image.
- **Region Trace to Master SVG** (`UnlimitedSVGRegionTrace`) — Traces masked crops at full DeepEncoder resolution and composites them into a grouped `<g id="...">` master SVG with namespaced `<defs>` IDs.

## Workflows

Five organized, drag-and-drop workflows live under [`workflows/`](workflows/README.md) (built exclusively with core ComfyUI nodes + `ComfyUI-Unlimited-SVG`):

1. [`01_basic_image_to_svg.json`](workflows/01_basic_image_to_svg.json) — Minimal quickstart Image → SVG + live throughput stats (`hybrid_w4a8`).
2. [`02_technical_cad_clean_and_qa.json`](workflows/02_technical_cad_clean_and_qa.json) — Deterministic CAD / chart / UI vectorization (`T=0.0`, 24K tokens), coordinate cleanup, and bypassable raster QA + PSNR/diff heatmap (`quality_w6a8`).
3. [`03_cached_encoder_style_comparison.json`](workflows/03_cached_encoder_style_comparison.json) — Encode image once (`UnlimitedSVGEncodeImage`) and compare two parallel decoding presets/seeds side by side with zero vision re-encoding.
4. [`04_region_trace_master_svg.json`](workflows/04_region_trace_master_svg.json) — Mask-guided region tracing (MaskEditor or batched SAM `[N, H, W]` masks) composited into a layered master SVG.
5. [`05_svg_cleanup_and_split_layers.json`](workflows/05_svg_cleanup_and_split_layers.json) — Standalone SVG utility (no model needed): strip gray padding, round decimals, split `paths_only` vs `text_only`, and export a 2048px transparent PNG + alpha mask.

## Quantization on Kaggle (2× T4) & Hugging Face Upload

Open [`notebooks/kaggle_quantize_unlimited_svg.ipynb`](notebooks/kaggle_quantize_unlimited_svg.ipynb) on Kaggle (`GPU T4 x2`, Internet On, `HF_TOKEN` secret), set `HF_REPO_ID`, and click **Run All** to build and push all four checkpoints:

1. `unlimited-svg-hybrid-w4a8.safetensors` (~2.35 GB, SM 8.0+, 4 GB VRAM friendly)
2. `unlimited-svg-quality-w6a8.safetensors` (~3.05 GB, SM 8.0+, 6-bit MoE + `lm_head`)
3. `unlimited-svg-int8-convrot.safetensors` (~3.45 GB, SM 7.5+ Turing & newer)
4. `unlimited-svg-bf16.safetensors` (~6.67 GB, lossless native ComfyUI BF16)

Or run locally via CLI:

```bash
python scripts/quantize_unlimited_svg.py \
  --source-dir /path/to/baidu-Unlimited-SVG \
  --output-dir /path/to/outputs \
  --variants hybrid_w4a8,quality_w6a8,int8_convrot,bf16
```

## License

Package code and upstream `baidu/Unlimited-SVG` weights are MIT licensed. See `LICENSE` and `NOTICE`.
