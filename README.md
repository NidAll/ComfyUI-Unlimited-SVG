# ComfyUI-Unlimited-SVG

A native ComfyUI V3 node pack for Baidu's Unlimited-SVG (`baidu/Unlimited-SVG`, MIT license). It turns raster images into structured, editable SVG code: CAD drawings, technical diagrams, charts, UI mockups, icons, illustrations and photos. The decoder runs from quantized single-file checkpoints, and the Hybrid W4A8 one fits entirely on a 4 GB GPU.

## Features

- Image to SVG with task presets for CAD and charts, icons and logos, illustrations, and photos, plus a `custom` mode for your own temperature and top-p.
- Output in ComfyUI's native `SVG` type, so it plugs straight into the built-in Save SVG node. The node also returns the raw SVG text and a JSON stats report.
- A live preview. The node draws the SVG while it generates, then swaps in the final file when the run ends.
- Best-of-N. Set `candidates` above 1 and the node writes several SVGs from one shared prefill, renders each, and keeps the one that best matches the input image. Candidate 0 always uses your own settings, so the result never scores below a normal run. Scoring combines SSIM, edge similarity, Lab colour error and the worst region of an 8×8 grid, and needs `resvg-py` or `cairosvg`.
- SVG repair that keeps the drawing. Truncated output gets its open tags closed. A duplicate attribute, a bare `&` or a stray control character in the middle of the file is fixed in place, and a tag the parser still rejects is removed on its own, so everything after it survives. A gradient reference to a missing id is pointed at the one existing id that shares its prefix.
- A loop guard. It stops a run that has fallen into a repeating token loop, and the repair step collapses the identical elements the loop left behind. The stats report how many copies were removed, along with XML validity, dangling references and the most-repeated element.
- Automatic letterbox removal. The model draws on a gray square canvas; the `viewBox` is cropped back to your image's own aspect ratio.
- Reusable image encodings. Encode an image once and try several seeds or presets without encoding it again.
- Region tracing. Trace masked crops at full encoder resolution and compose them into one layered SVG with namespaced `<defs>` ids.
- Render and compare. Rasterize any SVG to an `IMAGE` and `MASK`, with optional PSNR, SSIM and a diff heatmap against a reference image.

## Speed and memory

### Quantized checkpoints

Four self-contained single-file formats: `hybrid_w4a8`, `quality_w6a8`, `int8_convrot` and `bf16`. Each embeds its tokenizer and config, stores fused `qkv_proj` and `gate_up_proj`, and packs the MoE experts into 3D banks. The loader also reads unconverted `baidu/Unlimited-SVG` BF16 checkpoints and converts them on load.

The routed MoE `down_proj` is zero-padded offline from `K=896` to `1024`, which keeps ConvRot-256 outlier smoothing mathematically exact and compatible with `comfy_kitchen`. Hybrid W4A8 (about 2.35 GB on disk) needs about 1.8 GB of VRAM for the whole 2.93B decoder, so it stays resident on a 4 GB card. ComfyUI decides where `embed_tokens` lives; when the table is not resident, decode gathers its rows on the host.

### ComfyUI memory management

The DeepEncoder and the decoder are two ComfyUI-managed models (`ModelPatcher` or dynamic VRAM), loaded through `load_models_gpu` with a budget for the KV cache and activations. ComfyUI frees other models before they run and can evict them afterwards, so the next model in a workflow does not run out of memory. The pack never moves weights itself.

If growing the KV cache runs out of memory, ComfyUI is asked to free room once. A pinned decoder is then unpinned so its weights can page out, and decoding continues layer by layer. Only if that also fails does the run stop, with `stopped_reason: "out_of_memory"` and a repaired partial SVG.

### Triton MoE decode and CUDA graphs

A GPU-indexed Triton kernel runs the 6 active experts in each of the 11 MoE layers with no `.cpu()` routing syncs and no per-expert Python dispatch. It takes expert banks from ComfyUI's cast context, so it keeps working when weights are paged or offloaded. W4A8 and W6A8 GEMV tiles are tuned per decode width, and because the int8 products are exact, tiling never changes the output.

Whenever the decoder's weights stay put, the whole 12-layer decoder plus `lm_head` is captured as one CUDA graph per decode width (1, 2 and 4 tokens). That covers a fully loaded classic patcher, and dynamic VRAM when ComfyUI reports room for the decoder plus the starting KV tier; the decoder is then pinned through ComfyUI's prefetch API for the run. Each graph step takes its inputs from a single pinned host-to-device copy. When the decoder does not fit (for example `int8_convrot` on 4 GB), single-token steps use ComfyUI's per-layer CUDA graphs instead, re-captured whenever a layer's weights move; verify steps run eagerly, and layers that do not fit stream their weights. The whole-model path is not tied to W4A8: `quality_w6a8`, `int8_convrot` and `bf16` get it too on GPUs with room for them.

### Speculative decoding

SVG repeats itself, so the pack drafts tokens without a draft model: a rolling suffix lookup plus an XML tag-stack and SVG attribute trie predict markup such as `<path d="M`, `fill="#`, `stroke-width="` and `</g>`. Each GPU step verifies 1 or 3 drafted tokens. Greedy output is identical to normal decoding, and sampled output follows the same distribution through rejection sampling.

### Attention and KV cache

Upstream SAM global attention materializes a `(1, 12, 16384, 16384)` relative-position bias at `2048×2048`, about 6 GiB. Here it runs as fused Triton FlashAttention or Q-tiled SDPA in under 50 MiB, and ComfyUI can evict the 401M vision tower when the decoder needs the room.

The KV cache grows in tiers (`4K -> 8K -> 16K -> 32K`) and can be stored as INT8 or FP8, which halves the VRAM and bandwidth of a 32K context. Decode attention uses split-KV FlashDecoding for `head_dim=128`. `kv_cache_dtype: auto` picks INT8 on GPUs with 6 GB or less.

## Nodes

- Load Unlimited-SVG Model (`UnlimitedSVGLoader`) loads checkpoints from `ComfyUI/models/unlimited_svg/` or `text_encoders/`, with a choice of KV cache dtype and MoE backend. `device_strategy: full_gpu` forces a full load, `keep_vision_loaded` keeps the DeepEncoder resident while decoding (faster repeated encodes), and the other values let ComfyUI decide placement.
- Encode Image (Unlimited-SVG DeepEncoder) (`UnlimitedSVGEncodeImage`) runs the encoder once and caches the visual embeddings with their exact `pad_box`, for fast temperature and seed sweeps.
- Image to SVG (Unlimited-SVG) (`UnlimitedSVGGenerate`) generates the SVG with presets, speculative decoding, the loop guard, repair, Best-of-N `candidates` and letterbox removal. Best-of-N needs the `image` input connected.
- Clean & Optimize SVG (`UnlimitedSVGPostProcess`) repairs XML, strips gray canvas rects, rounds coordinates and filters elements (`all`, `paths_only`, `text_only`).
- Render & Compare SVG (`UnlimitedSVGRasterize`) rasterizes to `IMAGE` and `MASK` with `resvg-py` or `cairosvg`, and optionally scores the result against a reference image.
- Region Trace to Master SVG (`UnlimitedSVGRegionTrace`) traces masked crops and composites them into a grouped `<g id="...">` master SVG.

The live preview renders through an `<img>`, so scripts or external references in model output never run. The decode loop pays for an incremental tokenizer decode only a few times per second. Turn it off under Settings > Unlimited-SVG > Live preview. API runs without a client id send nothing.

## Workflows

Five drag-and-drop workflows live in [`workflows/`](workflows/README.md). They use only core ComfyUI nodes and this pack.

1. [`01_basic_image_to_svg.json`](workflows/01_basic_image_to_svg.json): minimal image to SVG with throughput stats (`hybrid_w4a8`).
2. [`02_technical_cad_clean_and_qa.json`](workflows/02_technical_cad_clean_and_qa.json): deterministic CAD, chart and UI vectorization (`T=0.0`, 24K tokens), coordinate cleanup, and a bypassable raster QA step with PSNR and a diff heatmap (`quality_w6a8`).
3. [`03_cached_encoder_style_comparison.json`](workflows/03_cached_encoder_style_comparison.json): encode once, then compare two presets or seeds side by side without re-encoding.
4. [`04_region_trace_master_svg.json`](workflows/04_region_trace_master_svg.json): mask-guided region tracing (MaskEditor or batched SAM `[N, H, W]` masks) composited into a layered master SVG.
5. [`05_svg_cleanup_and_split_layers.json`](workflows/05_svg_cleanup_and_split_layers.json): SVG cleanup with no model: strip gray padding, round decimals, split `paths_only` from `text_only`, and export a 2048 px transparent PNG with its alpha mask.

## Building the checkpoints

Open [`notebooks/kaggle_quantize_unlimited_svg.ipynb`](notebooks/kaggle_quantize_unlimited_svg.ipynb) on Kaggle (`GPU T4 x2`, Internet on, an `HF_TOKEN` secret), set `HF_REPO_ID`, and click Run All. It builds and uploads all four checkpoints:

| File | Size | GPU |
|---|---|---|
| `unlimited-svg-hybrid-w4a8.safetensors` | ~2.35 GB | SM 8.0+, fits 4 GB VRAM |
| `unlimited-svg-quality-w6a8.safetensors` | ~3.05 GB | SM 8.0+, 6-bit MoE and `lm_head` |
| `unlimited-svg-int8-convrot.safetensors` | ~3.45 GB | SM 7.5+ (Turing and newer) |
| `unlimited-svg-bf16.safetensors` | ~6.67 GB | lossless native ComfyUI BF16 |

Or run the converter locally:

```bash
python scripts/quantize_unlimited_svg.py \
  --source-dir /path/to/baidu-Unlimited-SVG \
  --output-dir /path/to/outputs \
  --variants hybrid_w4a8,quality_w6a8,int8_convrot,bf16
```

## Requirements

`requirements.txt` installs `safetensors`, `tokenizers`, `Pillow`, `numpy` and `resvg-py` (0.5 or newer), which renders SVGs and scores Best-of-N candidates; `cairosvg` works as a fallback. PyTorch, Triton and `comfy_kitchen` come with ComfyUI.

## License

The package code and the upstream `baidu/Unlimited-SVG` weights are MIT licensed. See `LICENSE` and `NOTICE`.
