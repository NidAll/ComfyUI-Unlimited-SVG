# Unlimited-SVG ComfyUI Workflows

Ready-to-import ComfyUI workflows for `ComfyUI-Unlimited-SVG`. Every workflow uses only built-in ComfyUI core nodes and `ComfyUI-Unlimited-SVG` nodes (zero third-party pack dependencies).

Drag and drop any `.json` file below directly onto the ComfyUI canvas.

| Workflow | Task | Recommended Checkpoint | Key Nodes Used |
| --- | --- | --- | --- |
| [`01_basic_image_to_svg.json`](01_basic_image_to_svg.json) | Quickstart single-image vectorization (icons, logos, illustrations) with throughput stats | `unlimited-svg-hybrid-w4a8.safetensors` | `UnlimitedSVGLoader`, `UnlimitedSVGGenerate`, `SaveSVGNode`, `PreviewAny` |
| [`02_technical_cad_clean_and_qa.json`](02_technical_cad_clean_and_qa.json) | Deterministic (`T=0.0`, 24K token budget) CAD / chart / UI vectorization, coordinate cleanup, and bypassable raster QA + PSNR/diff heatmap | `unlimited-svg-quality-w6a8.safetensors` | `UnlimitedSVGGenerate`, `UnlimitedSVGPostProcess`, `UnlimitedSVGRasterize`, `ImageCompare` |
| [`03_cached_encoder_style_comparison.json`](03_cached_encoder_style_comparison.json) | Run 2048×2048 DeepEncoder once, cache `vision_embeds`, and compare two parallel presets/seeds side by side without re-encoding | `unlimited-svg-hybrid-w4a8.safetensors` | `UnlimitedSVGEncodeImage`, 2× `UnlimitedSVGGenerate`, 2× `UnlimitedSVGRasterize`, `ImageCompare` |
| [`04_region_trace_master_svg.json`](04_region_trace_master_svg.json) | Mask-guided region tracing (MaskEditor or batched SAM `[N, H, W]` masks) composited into a single layered master SVG | `unlimited-svg-hybrid-w4a8.safetensors` | `UnlimitedSVGRegionTrace`, `UnlimitedSVGPostProcess`, `SaveSVGNode`, `UnlimitedSVGRasterize` |
| [`05_svg_cleanup_and_split_layers.json`](05_svg_cleanup_and_split_layers.json) | Standalone SVG utility (no model required): strip gray padding, round decimals, split `paths_only` vs `text_only`, and export a 2048px transparent PNG + alpha mask | None | `PrimitiveStringMultiline`, 2× `UnlimitedSVGPostProcess`, `UnlimitedSVGRasterize`, `MaskToImage` |

## Notes

- Place checkpoints under `ComfyUI/models/unlimited_svg/` (or `ComfyUI/models/text_encoders/`).
- Replace the placeholder `example.png` in `LoadImage` with your own image.
- Nodes that call `Render & Compare SVG` (`UnlimitedSVGRasterize`) require the optional `resvg-py` package (`pip install resvg-py`). In workflows `02`, `03`, `04`, and `05`, those QA/rasterization nodes can be bypassed cleanly while `Save SVG` continues to write `.svg` files in pure Python.
