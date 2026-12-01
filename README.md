# ComfyUI-Unlimited-SVG

Native, high-speed ComfyUI V3 custom node pack for **Baidu Unlimited-SVG** (`baidu/Unlimited-SVG`, MIT license) — converting raster images (CAD drawings, technical diagrams, charts, UI mockups, icons, illustrations, and photos) into structured, editable SVG code.

## Key Optimizations

- **Comfy-Kitchen Native Quantization (`W4A8` / `W6A8` / `INT8 ConvRot-256`)**:
  - Four self-contained single-file checkpoint formats (embedded `tokenizer_json` and `config_json`, fused `qkv_proj` and `gate_up_proj`, packed 3D `MoEExperts` banks) plus automatic loading of unconverted `baidu/Unlimited-SVG` BF16 checkpoints.
  - Zero-pads routed MoE `down_proj` (`K=896 -> 1024`) offline for mathematically exact orthogonal ConvRot-256 outlier smoothing and `comfy_kitchen` compatibility.
  - **Hybrid W4A8 (~2.35 GB)** keeps the entire 2.93B decoder resident in **~1.76 GB VRAM** (zero weight offloading even on 4 GB VRAM GPUs), with MMA-packed `W6A8` `lm_head` and CPU-pinned `embed_tokens`.
- **Zero-Sync GPU-Indexed Triton MoE Decode + Full CUDA Graphs**:
  - Eliminates blocking `.cpu()` routing synchronizations and per-expert Python dispatch across all 11 MoE layers (6 active experts/layer), capturing the entire 12-layer decoder + `lm_head` into CUDA graphs (`M=1..8`).
- **Lossless SVG Speculative Decoding**:
  - Draft-model-free rolling suffix lookup + XML tag-stack / SVG attribute trie predicts repeating SVG markup (`<path d="M`, `fill="#`, `stroke-width="`, `</g>`) and verifies `M=2..8` tokens per GPU step with 100% lossless greedy/sampled equivalence.
- **Fixes the 6 GiB SAM Global Attention OOM**:
  - Replaces upstream's materialized `(1, 12, 16384, 16384)` relative-position bias tensor at `2048×2048` with fused Triton FlashAttention / Q-tiled SDPA (`< 50 MiB`), and offloads the 401M vision tower immediately after producing the 1,057 visual embeddings.
- **Tiered INT8 / FP8 / BF16 Split-KV FlashDecoding (`head_dim=128`)**:
  - Grows KV capacity dynamically (`4K -> 8K -> 16K -> 32K`) and supports INT8/FP8 KV quantization to halve 32K KV VRAM and long-context bandwidth.

## Nodes

- **Load Unlimited-SVG Model** (`UnlimitedSVGLoader`) — Loads single-file native checkpoints from `ComfyUI/models/unlimited_svg/` (or `text_encoders/`) with configurable KV cache dtype, MoE backend, and VRAM strategy.
- **Encode Image (Unlimited-SVG DeepEncoder)** (`UnlimitedSVGEncodeImage`) — Runs DeepEncoder once and caches visual embeddings + exact `pad_box` for fast temperature/seed sweeps.
- **Image to SVG (Unlimited-SVG)** (`UnlimitedSVGGenerate`) — Task presets (`technical_cad_chart`, `ui_icon_logo`, `illustration_anime`, `natural_photo_scene`, `custom`), lossless SVG speculative decoding, anti-loop watchdog, XML truncation repair, and automatic gray-letterbox `viewBox` un-padding. Outputs ComfyUI's native `SVG` type (plugs straight into built-in **Save SVG**).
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
