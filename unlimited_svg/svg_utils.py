"""Image preprocessing, SVG extraction/repair, viewBox un-padding, optimization, and raster comparison."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
import re
from typing import Optional
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F


_SVG_BLOCK_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
_SVG_START_RE = re.compile(r"<svg\b[^>]*>", re.DOTALL | re.IGNORECASE)
_TAG_TOKEN_RE = re.compile(r"<(/?)([a-zA-Z][\w:-]*)([^>]*?)(/?)>")
_FLOAT_RE = re.compile(r"(?<![a-zA-Z0-9_#-])(-?\d+\.\d{3,})")
_GRAY_HEX_SET = {"#7f7f7f", "#808080", "#7e7e7e", "rgb(127,127,127)", "rgb(127, 127, 127)", "rgb(128,128,128)"}


@dataclass(frozen=True)
class PadBox:
    """Exact placement of the resized source image inside the square DeepEncoder canvas."""

    x: int
    y: int
    width: int
    height: int
    orig_width: int
    orig_height: int
    canvas_size: int


def tensor_to_pil_rgb_flat(image_tensor: torch.Tensor) -> Image.Image:
    """Convert ComfyUI IMAGE [H, W, C] (float 0..1, RGB or RGBA) to RGB PIL, compositing alpha onto white."""
    if image_tensor.ndim == 4:
        image_tensor = image_tensor[0]
    arr = (image_tensor.detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    if arr.shape[-1] == 4:
        rgba = Image.fromarray(arr, mode="RGBA")
        white = Image.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba.getchannel("A"))
        return white
    return Image.fromarray(arr[..., :3], mode="RGB")


def prepare_image_for_deepencoder(
    image_tensor: torch.Tensor,
    target_size: int = 2048,
    pad_color: tuple[int, int, int] = (127, 127, 127),
) -> tuple[torch.Tensor, PadBox]:
    """Match upstream Unlimited-SVG preprocessing and record the exact un-padding box.

    - Composites alpha onto white.
    - Bicubic aspect-preserving resize so max(W, H) == target_size.
    - Centers on gray (127, 127, 127) canvas.
    - Normalizes with mean=0.5, std=0.5 -> float32 [1, 3, target_size, target_size].
    """
    pil_rgb = tensor_to_pil_rgb_flat(image_tensor)
    orig_w, orig_h = pil_rgb.size
    scale = target_size / max(orig_w, orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    x0 = (target_size - new_w) // 2
    y0 = (target_size - new_h) // 2

    padded = ImageOps.pad(
        pil_rgb,
        (target_size, target_size),
        method=Image.Resampling.BICUBIC,
        color=pad_color,
    )
    arr = np.asarray(padded, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    pad_box = PadBox(
        x=x0,
        y=y0,
        width=new_w,
        height=new_h,
        orig_width=orig_w,
        orig_height=orig_h,
        canvas_size=target_size,
    )
    return tensor, pad_box


def extract_and_repair_svg(raw_text: str, repair: bool = True) -> tuple[str, bool]:
    """Extract `<svg>...</svg>` from raw model output, optionally repairing truncated XML.

    Returns `(svg_text, was_repaired)`.
    """
    m = _SVG_BLOCK_RE.search(raw_text)
    if m is not None:
        svg = m.group(0)
        try:
            ET.fromstring(svg)
            return svg, False
        except ET.ParseError:
            if not repair:
                raise
            return _repair_svg_xml(svg), True

    if not repair:
        raise ValueError("Model output did not contain a complete `<svg>...</svg>` block.")

    start_m = _SVG_START_RE.search(raw_text)
    if start_m is None:
        # Return a minimal valid empty SVG rather than crashing downstream nodes.
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"></svg>', True

    partial = raw_text[start_m.start() :]
    return _repair_svg_xml(partial), True


def _repair_svg_xml(fragment: str) -> str:
    """Close unclosed XML tags and drop any half-written trailing tag/attribute."""
    # Trim anything after the last complete `>` so partial tags like `<path d="M12.3` vanish cleanly.
    last_gt = fragment.rfind(">")
    if last_gt == -1:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"></svg>'
    cleaned = fragment[: last_gt + 1]

    # Walk tags to track unclosed elements and sanitize mismatched closings.
    stack: list[str] = []
    out_parts: list[str] = []
    cursor = 0
    for m in _TAG_TOKEN_RE.finditer(cleaned):
        out_parts.append(cleaned[cursor : m.start()])
        cursor = m.end()
        is_close, tag, attrs, self_close = m.group(1), m.group(2), m.group(3), m.group(4)
        if is_close:
            if tag in stack:
                while stack and stack[-1] != tag:
                    out_parts.append(f"</{stack.pop()}>")
                stack.pop()
                out_parts.append(m.group(0))
        else:
            out_parts.append(m.group(0))
            if not self_close:
                stack.append(tag)
    out_parts.append(cleaned[cursor:])

    while stack:
        out_parts.append(f"</{stack.pop()}>")

    repaired = "".join(out_parts)
    if 'xmlns=' not in repaired[:256]:
        repaired = repaired.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)

    try:
        ET.fromstring(repaired)
        return repaired
    except ET.ParseError:
        # Final fallback: drop trailing element chunks until XML parses cleanly.
        idx = repaired.rfind("<", 0, max(0, len(repaired) - 6))
        while idx > 0:
            candidate = _close_open_tags(repaired[:idx])
            try:
                ET.fromstring(candidate)
                return candidate
            except ET.ParseError:
                idx = repaired.rfind("<", 0, idx)
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"></svg>'


def _close_open_tags(prefix: str) -> str:
    last_gt = prefix.rfind(">")
    if last_gt == -1:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"></svg>'
    s = prefix[: last_gt + 1]
    stack: list[str] = []
    for m in _TAG_TOKEN_RE.finditer(s):
        is_close, tag, self_close = m.group(1), m.group(2), m.group(4)
        if is_close:
            if stack and stack[-1] == tag:
                stack.pop()
        elif not self_close:
            stack.append(tag)
    return s + "".join(f"</{t}>" for t in reversed(stack))


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if vb:
        nums = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
        if len(nums) == 4 and nums[2] > 0 and nums[3] > 0:
            return nums[0], nums[1], nums[2], nums[3]
    w = _parse_length(root.attrib.get("width"), 2048.0)
    h = _parse_length(root.attrib.get("height"), 2048.0)
    return 0.0, 0.0, w, h


def _parse_length(val: Optional[str], default: float) -> float:
    if not val:
        return default
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)", val)
    return float(m.group(1)) if m else default


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def unpad_and_clean_svg(
    svg_text: str,
    pad_box: Optional[PadBox] = None,
    strip_gray_bg: bool = True,
    round_decimals: int = 2,
    element_filter: str = "all",
) -> str:
    """Crop gray DeepEncoder letterbox from viewBox, strip gray background rects, round floats, and filter elements."""
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(svg_text)
    vx, vy, vw, vh = _parse_viewbox(root)

    # 1) Strip full-canvas gray letterbox rects emitted because of the (127,127,127) DeepEncoder canvas.
    if strip_gray_bg:
        to_remove = []
        for child in list(root):
            if _local_tag(child.tag) == "rect":
                fill = (child.attrib.get("fill") or "").strip().lower()
                rw = _parse_length(child.attrib.get("width"), 0.0)
                rh = _parse_length(child.attrib.get("height"), 0.0)
                if fill in _GRAY_HEX_SET and rw >= 0.9 * vw and rh >= 0.9 * vh:
                    to_remove.append(child)
        for node in to_remove:
            root.remove(node)

    # 2) Optional element filtering (useful for CAD paths-only or text-only extraction).
    if element_filter != "all":
        _filter_elements_inplace(root, element_filter)

    # 3) Un-pad viewBox from square canvas back to the source image's exact aspect ratio.
    if pad_box is not None and (pad_box.width != pad_box.canvas_size or pad_box.height != pad_box.canvas_size):
        sx = vw / float(pad_box.canvas_size)
        sy = vh / float(pad_box.canvas_size)
        nx = vx + pad_box.x * sx
        ny = vy + pad_box.y * sy
        nw = pad_box.width * sx
        nh = pad_box.height * sy
        root.attrib["viewBox"] = f"{nx:.2f} {ny:.2f} {nw:.2f} {nh:.2f}"
        root.attrib["width"] = str(pad_box.orig_width)
        root.attrib["height"] = str(pad_box.orig_height)

    out = ET.tostring(root, encoding="unicode")
    if round_decimals >= 0:
        fmt = f"{{:.{round_decimals}f}}"

        def _round_match(m: re.Match) -> str:
            s = fmt.format(float(m.group(1)))
            if "." in s:
                s = s.rstrip("0").rstrip(".")
            return s if s != "-0" else "0"

        out = _FLOAT_RE.sub(_round_match, out)
    return out


def _filter_elements_inplace(parent: ET.Element, mode: str) -> None:
    shape_tags = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
    text_tags = {"text", "tspan"}
    structural_tags = {"g", "defs", "linearGradient", "radialGradient", "stop", "clipPath", "mask", "pattern", "style"}
    for child in list(parent):
        tag = _local_tag(child.tag)
        if tag in structural_tags:
            _filter_elements_inplace(child, mode)
            if tag == "g" and len(child) == 0:
                parent.remove(child)
        elif mode == "paths_only" and tag not in shape_tags:
            parent.remove(child)
        elif mode == "text_only" and tag not in text_tags:
            parent.remove(child)


def count_svg_elements(svg_text: str) -> dict[str, int]:
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return {"valid_xml": 0, "total_elements": 0, "paths": 0, "texts": 0, "groups": 0}
    total = paths = texts = groups = 0
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag == "svg":
            continue
        total += 1
        if tag == "path":
            paths += 1
        elif tag in ("text", "tspan"):
            texts += 1
        elif tag == "g":
            groups += 1
    return {"valid_xml": 1, "total_elements": total, "paths": paths, "texts": texts, "groups": groups}


def rasterize_svg(
    svg_text: str,
    width: int = 1024,
    height: int = 0,
    background: str = "white",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rasterize SVG to ComfyUI IMAGE [1, H, W, 3] and alpha MASK [1, H, W].

    Uses `resvg_py` (preferred, fast & spec-compliant) or `cairosvg` if installed.
    """
    png_bytes: Optional[bytes] = None

    try:
        import resvg_py

        kwargs = {"width": int(width)} if width > 0 else {}
        if height > 0:
            kwargs["height"] = int(height)
        png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, **kwargs)
    except ImportError:
        try:
            import cairosvg

            kwargs = {}
            if width > 0:
                kwargs["output_width"] = int(width)
            if height > 0:
                kwargs["output_height"] = int(height)
            png_bytes = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), **kwargs)
        except ImportError as exc:
            raise RuntimeError(
                "SVG rasterization requires `resvg-py` (recommended: `pip install resvg-py`) or `cairosvg`."
            ) from exc

    rgba = Image.open(BytesIO(png_bytes)).convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    alpha = arr[..., 3]
    rgb = arr[..., :3]

    if background == "white":
        bg = np.ones_like(rgb)
        rgb = rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
    elif background == "black":
        rgb = rgb * alpha[..., None]
    elif background == "gray":
        bg = np.full_like(rgb, 127.0 / 255.0)
        rgb = rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
    # "transparent": keep uncomposited RGB alongside alpha mask.

    img_t = torch.from_numpy(np.ascontiguousarray(rgb)).unsqueeze(0)
    mask_t = torch.from_numpy(np.ascontiguousarray(alpha)).unsqueeze(0)
    return img_t, mask_t


def compare_raster_images(
    rendered: torch.Tensor,
    reference: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute PSNR, windowed SSIM, L1 error, and an amplified visual diff heatmap [1, H, W, 3]."""
    r = rendered[0] if rendered.ndim == 4 else rendered
    ref = reference[0] if reference.ndim == 4 else reference
    ref = ref[..., :3].float()
    r = r[..., :3].float()

    if ref.shape[:2] != r.shape[:2]:
        ref = F.interpolate(
            ref.permute(2, 0, 1).unsqueeze(0),
            size=(r.shape[0], r.shape[1]),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0)

    diff = (r - ref).abs()
    mae = float(diff.mean().item())
    mse = float(diff.pow(2).mean().item())
    psnr = 100.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)

    # Lightweight 11x11 box-windowed SSIM in pure PyTorch.
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    x = r.permute(2, 0, 1).unsqueeze(0)
    y = ref.permute(2, 0, 1).unsqueeze(0)
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sig_x = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2) + 1e-8
    )
    ssim = float(ssim_map.mean().clamp(0.0, 1.0).item())

    # Amplified red-yellow error heatmap over dimmed reference.
    err_mag = (diff.mean(dim=-1, keepdim=True) * 4.0).clamp(0.0, 1.0)
    heat = torch.cat((err_mag, (err_mag * 2.0 - 1.0).clamp(0.0, 1.0), torch.zeros_like(err_mag)), dim=-1)
    vis = (ref * 0.35 + heat * 0.65).clamp(0.0, 1.0).unsqueeze(0)

    return vis, {"psnr": round(psnr, 2), "ssim": round(ssim, 4), "mae": round(mae, 4)}


def composite_region_svgs(
    canvas_width: int,
    canvas_height: int,
    regions: list[tuple[int, int, int, int, str, str]],
) -> str:
    """Merge multiple region SVGs `[(x, y, w, h, svg_text, label), ...]` into one grouped master SVG.

    Namespaces `id="..."` / `url(#...)` references per region so gradients and clipPaths never collide.
    """
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    master = ET.Element(
        "{http://www.w3.org/2000/svg}svg",
        {
            "viewBox": f"0 0 {canvas_width} {canvas_height}",
            "width": str(canvas_width),
            "height": str(canvas_height),
        },
    )

    for idx, (rx, ry, rw, rh, svg_text, label) in enumerate(regions):
        prefix = f"r{idx}_"
        # Namespace internal IDs and url(#id) / href="#id" references before parsing.
        ns_svg = re.sub(r'\bid="([^"]+)"', rf'id="{prefix}\1"', svg_text)
        ns_svg = re.sub(r"url\(#([^)]+)\)", rf"url(#{prefix}\1)", ns_svg)
        ns_svg = re.sub(r'href="#([^"]+)"', rf'href="#{prefix}\1"', ns_svg)

        sub_root = ET.fromstring(ns_svg)
        vx, vy, vw, vh = _parse_viewbox(sub_root)
        sx = rw / max(vw, 1e-6)
        sy = rh / max(vh, 1e-6)
        tx = rx - vx * sx
        ty = ry - vy * sy

        group = ET.SubElement(
            master,
            "g",
            {
                "id": label or f"region_{idx}",
                "transform": f"translate({tx:.2f},{ty:.2f}) scale({sx:.5f},{sy:.5f})",
            },
        )
        for child in list(sub_root):
            group.append(child)

    return ET.tostring(master, encoding="unicode")
