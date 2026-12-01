#!/usr/bin/env python3
"""Quantize and package baidu/Unlimited-SVG into ComfyUI-native single-file checkpoints.

Produces four self-contained `.safetensors` checkpoints (all sharing one native schema:
fused `qkv_proj`, fused `gate_up_proj`, packed 3D `MoEExperts` banks, dropped dead CLIP
`patch_embedding`, and embedded `tokenizer_json` + `config_json` uint8 tensors):

1. `unlimited-svg-hybrid-w4a8.safetensors` (~2.35 GB — 4 GB VRAM Extreme-Speed Hero)
   - Routed MoE `gate_up_proj` + zero-padded `down_proj` (896->1024): `asym_w4a8_int8`
   - `lm_head`: `w6a8_int8` (optional `--lm-head-w4a8` for 3.2x faster logits)
   - Attention, Shared Experts, Layer 0 `gate_up_proj`, SAM/CLIP linears: `int8_tensorwise` ConvRot-256
   - Layer 0 `down_proj` (K=6848): `int8_tensorwise` ConvRot-64
   - `embed_tokens`: `int8_tensorwise` per-channel
   - Routers, Norms, Projector, SAM Convs, Pos/RelPos Embeddings: protected BF16

2. `unlimited-svg-quality-w6a8.safetensors` (~3.05 GB — Ultra-High-Precision Quant)
   - Routed MoE `gate_up_proj` + zero-padded `down_proj` + `lm_head`: `w6a8_int8` (uniform -31..31, scale search)
   - Dense/Vision/Embeddings/Protected identical to `hybrid_w4a8`

3. `unlimited-svg-int8-convrot.safetensors` (~3.45 GB — Broad SM 7.5+ Turing/Ampere/Ada/Hopper)
   - All ConvRot-256 aligned linears (including MoE banks w/ padded `down_proj` & `lm_head`): `int8_tensorwise` ConvRot-256
   - Layer 0 `down_proj`: `int8_tensorwise` ConvRot-64; `embed_tokens`: `int8_tensorwise` per-channel; protected BF16

4. `unlimited-svg-bf16.safetensors` (~6.67 GB — Lossless Native ComfyUI BF16)
   - Full BF16 with fused QKV, fused gate_up, packed unpadded (K=896) MoE banks, embedded tokenizer/config

Works on Kaggle 2x T4 (SM 7.5), P100, L4, A100, or local GPUs/CPU:
- Uses `comfy_kitchen` directly when installed (`use_backend("eager")` on SM < 8.0).
- Includes a bit-exact pure-PyTorch codec fallback matching `comfy_kitchen` layouts
  byte-for-byte so Kaggle needs no custom CUDA wheel installation.
- Parallelizes layer quantization across all visible CUDA devices.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

try:
    import comfy_kitchen as _ck
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorWiseINT8Layout

    _HAS_CK = True
except ImportError:
    _ck = None
    AsymW4A8Int8Layout = None
    TensorWiseINT8Layout = None
    _HAS_CK = False


DEFAULT_SOURCE_REPO = "baidu/Unlimited-SVG"
DEFAULT_SOURCE_REV = "b75458ab68df9088cbb3ad64db7ea59ac6d062d6"

VARIANT_FILENAMES = {
    "hybrid_w4a8": "unlimited-svg-hybrid-w4a8.safetensors",
    "quality_w6a8": "unlimited-svg-quality-w6a8.safetensors",
    "int8_convrot": "unlimited-svg-int8-convrot.safetensors",
    "bf16": "unlimited-svg-bf16.safetensors",
}

# Exact frozen Lloyd-Max 16-level codebook matching comfy_kitchen.tensor.w4a8_packed._FIXED_LUT.
_FIXED_LUT16 = (
    -0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720,
    0.052541, 0.156985, 0.265284, 0.379533, 0.502636, 0.638953, 0.794876, 0.980671,
)
_E4M3_MAX_FINITE_BITS = 0x7E
_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def encode_json_u8(payload: dict[str, Any] | str) -> torch.Tensor:
    raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


# ==============================================================================
# Pure-PyTorch Bit-Exact comfy_kitchen Codecs (Fallback when comfy_kitchen absent)
# ==============================================================================

def _build_hadamard(size: int, device: torch.device) -> torch.Tensor:
    key = (size, str(device))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = (h / (size ** 0.5)).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def _rotate_weight_fp32(w: torch.Tensor, group_size: int) -> torch.Tensor:
    n, k = w.shape
    h = _build_hadamard(group_size, w.device)
    return torch.matmul(w.view(n, k // group_size, group_size), h.t()).reshape(n, k)


def _pack_codes_pure(unsigned: torch.Tensor, bits: int) -> torch.Tensor:
    low = ((unsigned[:, 0::2] & 15) | ((unsigned[:, 1::2] & 15) << 4)).to(torch.int8)
    if bits == 4:
        return low.contiguous()
    if bits == 6:
        # 2-bit top plane: 4 codes per byte -> col c at byte c//4, bit 2*(c%4).
        hi = (
            ((unsigned[:, 0::4] >> 4) & 3)
            | (((unsigned[:, 1::4] >> 4) & 3) << 2)
            | (((unsigned[:, 2::4] >> 4) & 3) << 4)
            | (((unsigned[:, 3::4] >> 4) & 3) << 6)
        ).to(torch.int8)
        return torch.cat((low, hi), dim=1).contiguous()
    raise ValueError(f"Unsupported bits: {bits}")


def _assign_grid_pure(grouped_w: torch.Tensor, levels: torch.Tensor, s_channel: torch.Tensor, target: Optional[torch.Tensor] = None) -> torch.Tensor:
    n, groups, gsize = grouped_w.shape
    last = levels.shape[-1] - 1
    lv = levels.reshape(n * groups, last + 1).contiguous()
    if target is None:
        target = grouped_w / s_channel.view(-1, 1, 1)
    tg = target.reshape(n * groups, gsize).contiguous()
    pos = torch.searchsorted(lv, tg)
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    dlo = (tg - torch.gather(lv, 1, lo)).abs_()
    dhi = (tg - torch.gather(lv, 1, hi)).abs_()
    return torch.where(dhi < dlo, hi, lo).to(torch.int32).reshape(n, groups, gsize)


def _grid_levels_pure(level_table: torch.Tensor, s_rel: torch.Tensor) -> torch.Tensor:
    return (level_table.view(1, 1, -1) * s_rel.float().unsqueeze(-1)).round_().clamp_(-127, 127)


def _pure_quantize_int8(
    w_fp32: torch.Tensor,
    convrot: bool,
    convrot_groupsize: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Process in bounded row chunks to keep VRAM low on T4/CPU.
    n, k = w_fp32.shape
    chunk = max(256, min(n, (1 << 22) // max(k, 1)))
    q_parts = []
    s_parts = []
    for r0 in range(0, n, chunk):
        sub = w_fp32[r0 : r0 + chunk]
        if convrot:
            sub = _rotate_weight_fp32(sub, convrot_groupsize)
        scale = (sub.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = (sub / scale).round_().clamp_(-127, 127).to(torch.int8)
        q_parts.append(q)
        s_parts.append(scale.float())
    return torch.cat(q_parts, dim=0).contiguous(), torch.cat(s_parts, dim=0).contiguous()


def _pure_quantize_wxa8(
    w_fp32: torch.Tensor,
    bits: int,
    group_size: int = 16,
    convrot_groupsize: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Bit-exact pure-PyTorch implementation of comfy_kitchen W4A8 (codebook) & W6A8 (uniform + scale search)."""
    n, k = w_fp32.shape
    device = w_fp32.device
    groups = k // group_size
    chunk = max(128, min(n, (1 << 21) // max(k, 1)))

    if bits == 4:
        codebook = torch.tensor(_FIXED_LUT16, dtype=torch.float32, device=device)
        level_table = codebook
    elif bits == 6:
        codebook = None
        level_table = torch.arange(-31, 32, dtype=torch.float32, device=device)
    else:
        raise ValueError(f"Unsupported bits: {bits}")

    q_parts = []
    srel_parts = []
    sch_parts = []

    for r0 in range(0, n, chunk):
        sub = _rotate_weight_fp32(w_fp32[r0 : r0 + chunk], convrot_groupsize)
        nr = sub.shape[0]
        gw = sub.view(nr, groups, group_size)
        amax = gw.abs().amax(dim=-1, keepdim=True)

        if bits == 6:
            gscale = (amax / 31.0).clamp(min=1e-8)
            q_idx = ((gw / gscale).round_().clamp_(-31, 31) + 31).to(torch.int32)
        else:
            gscale = amax.clamp(min=1e-8)
            norm = gw / gscale
            pos = torch.searchsorted(level_table, norm.contiguous())
            lo = (pos - 1).clamp(0, 15)
            hi = pos.clamp(0, 15)
            q_idx = torch.where((norm - level_table[hi]).abs_() < (norm - level_table[lo]).abs_(), hi, lo).to(torch.int32)

        # 2-pass ALS group-scale refinement (matches comfy_kitchen _ALS_ITERS = 2).
        for _ in range(2):
            ql = level_table[q_idx]
            gscale = ((gw * ql).sum(-1, keepdim=True) / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
            if bits == 6:
                q_idx = ((gw / gscale).round_().clamp_(-31, 31) + 31).to(torch.int32)
            else:
                norm = gw / gscale
                pos = torch.searchsorted(level_table, norm.contiguous())
                lo = (pos - 1).clamp(0, 15)
                hi = pos.clamp(0, 15)
                q_idx = torch.where((norm - level_table[hi]).abs_() < (norm - level_table[lo]).abs_(), hi, lo).to(torch.int32)

        shifted = level_table[q_idx] * gscale
        s_channel = (shifted.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
        s_rel = (gscale.squeeze(-1) / s_channel.unsqueeze(1)).to(torch.float8_e4m3fn).contiguous()

        if bits == 6:
            # Grid-aware +-1 e4m3 ULP neighbor scale search (exact comfy_kitchen _search_group_scale).
            target = gw / s_channel.view(-1, 1, 1)
            raw = s_rel.view(torch.uint8)
            cands = [
                s_rel.float(),
                (raw.to(torch.int32) - 1).clamp(min=1).to(torch.uint8).view(torch.float8_e4m3fn).float(),
                (raw.to(torch.int32) + 1).clamp(max=_E4M3_MAX_FINITE_BITS).to(torch.uint8).view(torch.float8_e4m3fn).float(),
            ]
            best_s = cands[0]
            lv0 = _grid_levels_pure(level_table, best_s)
            best_idx = _assign_grid_pure(gw, lv0, s_channel, target=target)
            best_err = (torch.gather(lv0, 2, best_idx.long()) - target).pow_(2).sum(-1)
            for cand in cands[1:]:
                lv = _grid_levels_pure(level_table, cand)
                idx = _assign_grid_pure(gw, lv, s_channel, target=target)
                err = (torch.gather(lv, 2, idx.long()) - target).pow_(2).sum(-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_s = torch.where(better, cand, best_s)
                best_idx = torch.where(better.unsqueeze(-1), idx, best_idx)
            s_rel = best_s.to(torch.float8_e4m3fn).contiguous()
            unsigned = (best_idx + 1).view(nr, k)  # uniform 6-bit stores q + 32 in [1..63]
        else:
            lv = _grid_levels_pure(level_table, s_rel)
            unsigned = _assign_grid_pure(gw, lv, s_channel).view(nr, k)

        q_parts.append(_pack_codes_pure(unsigned, bits))
        srel_parts.append(s_rel)
        sch_parts.append(s_channel.float())

    return (
        torch.cat(q_parts, dim=0).contiguous(),
        torch.cat(srel_parts, dim=0).contiguous(),
        torch.cat(sch_parts, dim=0).contiguous(),
        codebook,
    )


def _needs_eager_ck(device: torch.device) -> bool:
    if not _HAS_CK or device.type != "cuda":
        return True
    if torch.cuda.get_device_capability(device) < (8, 0):
        return True
    try:
        return not _ck.registry.is_available("cuda")
    except Exception:
        return True


def quantize_linear_int8(
    weight: torch.Tensor,
    device: torch.device,
    convrot: bool = True,
    convrot_groupsize: int = 256,
    use_pure: bool = False,
) -> dict[str, torch.Tensor]:
    w = weight.to(device=device, dtype=torch.float32)
    if _HAS_CK and not use_pure:
        ctx = _ck.use_backend("eager") if _needs_eager_ck(device) else contextlib.nullcontext()
        with ctx:
            qdata, params = TensorWiseINT8Layout.quantize(
                w,
                per_channel=True,
                convrot=convrot,
                convrot_groupsize=convrot_groupsize,
            )
        scale = params.scale
    else:
        qdata, scale = _pure_quantize_int8(w, convrot=convrot, convrot_groupsize=convrot_groupsize)

    cq: dict[str, Any] = {"format": "int8_tensorwise"}
    if convrot:
        cq["convrot"] = True
        cq["convrot_groupsize"] = convrot_groupsize
    return {
        "weight": qdata.to(device="cpu", dtype=torch.int8).contiguous(),
        "weight_scale": scale.to(device="cpu", dtype=torch.float32).contiguous(),
        "comfy_quant": encode_json_u8(cq),
    }


def quantize_linear_wxa8(
    weight: torch.Tensor,
    device: torch.device,
    bits: int = 4,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    use_pure: bool = False,
) -> dict[str, torch.Tensor]:
    w = weight.to(device=device, dtype=torch.float32)
    if _HAS_CK and not use_pure:
        ctx = _ck.use_backend("eager") if _needs_eager_ck(device) else contextlib.nullcontext()
        with ctx:
            qdata, params = AsymW4A8Int8Layout.quantize(
                w,
                group_size=group_size,
                convrot_groupsize=convrot_groupsize,
                symmetric=True,
                scale_dtype=torch.float8_e4m3fn,
                codebook=(bits == 4),
                bits=bits,
                scale_search=(bits == 6),
            )
        s_rel = params.scale
        s_ch = params.s_channel
        cb = params.codebook
    else:
        qdata, s_rel, s_ch, cb = _pure_quantize_wxa8(
            w, bits=bits, group_size=group_size, convrot_groupsize=convrot_groupsize
        )

    fmt_name = "asym_w4a8_int8" if bits == 4 else "w6a8_int8"
    cq = {
        "format": fmt_name,
        "group_size": group_size,
        "convrot": True,
        "convrot_groupsize": convrot_groupsize,
    }
    out = {
        "weight": qdata.to(device="cpu", dtype=torch.int8).contiguous(),
        "weight_s_rel": s_rel.to(device="cpu", dtype=torch.float8_e4m3fn).contiguous(),
        "weight_s_channel": s_ch.to(device="cpu", dtype=torch.float32).contiguous(),
        "comfy_quant": encode_json_u8(cq),
    }
    if cb is not None:
        out["weight_codebook"] = cb.to(device="cpu", dtype=torch.float32).contiguous()
    return out


def quantize_moe_bank(
    bank_3d: torch.Tensor,
    device: torch.device,
    mode: str,
    use_pure: bool = False,
) -> dict[str, torch.Tensor]:
    """Quantize a [E, out, in] MoE expert bank into ComfyUI's native 3D MoEExperts layout."""
    num_experts, out_f, in_f = bank_3d.shape
    flat = bank_3d.reshape(num_experts * out_f, in_f)

    if mode == "w4a8":
        res = quantize_linear_wxa8(flat, device, bits=4, use_pure=use_pure)
        cq = json.loads(res["comfy_quant"].numpy().tobytes())
        cq["num_experts"] = num_experts
        out = {
            "weight": res["weight"].reshape(num_experts, out_f, -1).contiguous(),
            "weight_s_rel": res["weight_s_rel"].reshape(num_experts, out_f, -1).contiguous(),
            "weight_s_channel": res["weight_s_channel"].reshape(num_experts, out_f).contiguous(),
            "weight_codebook": res["weight_codebook"],
            "comfy_quant": encode_json_u8(cq),
        }
        return out

    if mode == "w6a8":
        res = quantize_linear_wxa8(flat, device, bits=6, use_pure=use_pure)
        cq = json.loads(res["comfy_quant"].numpy().tobytes())
        cq["num_experts"] = num_experts
        return {
            "weight": res["weight"].reshape(num_experts, out_f, -1).contiguous(),
            "weight_s_rel": res["weight_s_rel"].reshape(num_experts, out_f, -1).contiguous(),
            "weight_s_channel": res["weight_s_channel"].reshape(num_experts, out_f).contiguous(),
            "comfy_quant": encode_json_u8(cq),
        }

    if mode == "int8_convrot":
        res = quantize_linear_int8(flat, device, convrot=True, convrot_groupsize=256, use_pure=use_pure)
        cq = json.loads(res["comfy_quant"].numpy().tobytes())
        cq["num_experts"] = num_experts
        return {
            "weight": res["weight"].reshape(num_experts, out_f, in_f).contiguous(),
            "weight_scale": res["weight_scale"].reshape(num_experts, out_f, 1).contiguous(),
            "comfy_quant": encode_json_u8(cq),
        }

    raise ValueError(f"Unsupported MoE bank mode: {mode!r}")


# ==============================================================================
# Native Schema Assembly & Multi-GPU Variant Export
# ==============================================================================

def _detect_image_token_id(tokenizer_str: str, default: int = 128815) -> int:
    try:
        tok_obj = json.loads(tokenizer_str)
        for item in tok_obj.get("added_tokens", []):
            if item.get("content") == "<image>" and "id" in item:
                return int(item["id"])
        vocab = tok_obj.get("model", {}).get("vocab", {})
        if isinstance(vocab, dict) and "<image>" in vocab:
            return int(vocab["<image>"])
    except Exception:
        pass
    return default


def _parse_config_from_source(source_dir: Path, sf_keys: set[str], sf, tokenizer_str: str = "") -> dict[str, Any]:
    cfg_path = source_dir / "config.json"
    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        lang = raw.get("language_config", raw)
        vis = raw.get("vision_config", {})
        sam_w = vis.get("width", {}).get("sam_vit_b", {})
        clip_w = vis.get("width", {}).get("clip-l-14-224", {})
        proj = raw.get("projector_config", {})
        sam_out_chans = int(sf.get_slice("model.sam_model.neck.0.weight").get_shape()[0]) if "model.sam_model.neck.0.weight" in sf_keys else 256
        global_idxs = [int(x) for x in sam_w.get("global_attn_indexes", [2, 5, 8, 11])]
        sam_win = 14
        for bi in range(int(sam_w.get("layers", 12))):
            rk = f"model.sam_model.blocks.{bi}.attn.rel_pos_h"
            if bi not in global_idxs and rk in sf_keys:
                sam_win = (int(sf.get_slice(rk).get_shape()[0]) + 1) // 2
                break
        return {
            "vocab_size": int(lang.get("vocab_size", 129280)),
            "hidden_size": int(lang.get("hidden_size", 1280)),
            "intermediate_size": int(lang.get("intermediate_size", 6848)),
            "moe_intermediate_size": int(lang.get("moe_intermediate_size", 896)),
            "moe_down_in_features": int(lang.get("moe_intermediate_size", 896)),
            "num_hidden_layers": int(lang.get("num_hidden_layers", 12)),
            "num_attention_heads": int(lang.get("num_attention_heads", 10)),
            "num_key_value_heads": int(lang.get("num_key_value_heads", 10)),
            "first_k_dense_replace": int(lang.get("first_k_dense_replace", 1)),
            "moe_layer_freq": int(lang.get("moe_layer_freq", 1)),
            "n_routed_experts": int(lang.get("n_routed_experts", 64)),
            "n_shared_experts": int(lang.get("n_shared_experts", 2)),
            "num_experts_per_tok": int(lang.get("num_experts_per_tok", 6)),
            "routed_scaling_factor": float(lang.get("routed_scaling_factor", 1.0)),
            "norm_topk_prob": bool(lang.get("norm_topk_prob", False)),
            "scoring_func": str(lang.get("scoring_func", "softmax")),
            "rms_norm_eps": float(lang.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(lang.get("rope_theta", 10000.0)),
            "max_position_embeddings": int(lang.get("max_position_embeddings", 32768)),
            "bos_token_id": int(lang.get("bos_token_id", 0)),
            "eos_token_id": int(lang.get("eos_token_id", 1)),
            "pad_token_id": int(lang.get("pad_token_id", 2)),
            "image_token_id": _detect_image_token_id(tokenizer_str, default=128815),
            "sam_img_size": int(vis.get("image_size", 1024)),
            "sam_patch_size": 16,
            "sam_embed_dim": int(sam_w.get("width", 768)),
            "sam_depth": int(sam_w.get("layers", 12)),
            "sam_num_heads": int(sam_w.get("heads", 12)),
            "sam_mlp_ratio": 4,
            "sam_out_chans": sam_out_chans,
            "sam_window_size": sam_win,
            "sam_global_attn_indexes": global_idxs,
            "sam_downsample_channels": [int(x) for x in sam_w.get("downsample_channels", [512, 1024])],
            "clip_hidden_size": int(clip_w.get("width", 1024)),
            "clip_num_layers": int(clip_w.get("layers", 24)),
            "clip_num_heads": int(clip_w.get("heads", 16)),
            "clip_ffn_hidden_size": int(clip_w.get("width", 1024)) * 4,
            "clip_image_size": int(clip_w.get("image_size", 224)),
            "clip_patch_size": int(clip_w.get("patch_size", 14)),
            "clip_ln_eps": 1e-5,
            "projector_input_dim": int(proj.get("input_dim", 2048)),
            "fused_qkv": True,
            "fused_gate_up": True,
            "packed_moe_banks": True,
        }
    raise FileNotFoundError(f"config.json not found in {source_dir}")


def _pad_last_dim_to_multiple(t: torch.Tensor, multiple: int) -> torch.Tensor:
    rem = t.shape[-1] % multiple
    if rem == 0:
        return t
    return F.pad(t, (0, multiple - rem), value=0)


def _is_vision_quantizable_linear(key: str, tensor: torch.Tensor) -> bool:
    if tensor.ndim != 2 or not key.endswith(".weight"):
        return False
    if key.startswith("model.sam_model.blocks.") and (
        ".attn.qkv.weight" in key or ".attn.proj.weight" in key or ".mlp.lin1.weight" in key or ".mlp.lin2.weight" in key
    ):
        return tensor.shape[1] % 256 == 0
    if key.startswith("model.vision_model.transformer.layers.") and (
        ".self_attn.qkv_proj.weight" in key
        or ".self_attn.out_proj.weight" in key
        or ".mlp.fc1.weight" in key
        or ".mlp.fc2.weight" in key
    ):
        return tensor.shape[1] % 256 == 0
    return False


def build_variant(
    source_dir: Path,
    output_path: Path,
    variant: str,
    devices: list[torch.device],
    lm_head_w4a8: bool = False,
    use_pure: bool = False,
) -> dict[str, Any]:
    """Convert raw `baidu/Unlimited-SVG` folder into a single-file native ComfyUI checkpoint."""
    t0 = time.perf_counter()
    weights_candidates = sorted(source_dir.glob("model*.safetensors"))
    if not weights_candidates:
        raise FileNotFoundError(f"No model*.safetensors found in {source_dir}")
    src_file = weights_candidates[0]
    tok_path = source_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found in {source_dir}")
    tokenizer_str = tok_path.read_text(encoding="utf-8")

    with safe_open(str(src_file), framework="pt", device="cpu") as sf:
        all_keys = set(sf.keys())
        cfg = _parse_config_from_source(source_dir, all_keys, sf, tokenizer_str=tokenizer_str)

        num_layers = cfg["num_hidden_layers"]
        n_experts = cfg["n_routed_experts"]
        moe_i = cfg["moe_intermediate_size"]
        first_dense = cfg["first_k_dense_replace"]
        moe_freq = cfg["moe_layer_freq"]

        # Pad routed MoE down_proj K to multiple of 256 for all quantized variants (896 -> 1024).
        pad_moe_down = variant != "bf16" and (moe_i % 256 != 0)
        padded_down_k = ((moe_i + 255) // 256) * 256 if pad_moe_down else moe_i
        cfg["moe_down_in_features"] = padded_down_k
        cfg["variant"] = variant

        # Build canonical unfused -> fused job list.
        out_tensors: dict[str, torch.Tensor] = {}
        consumed_keys: set[str] = {"model.vision_model.embeddings.patch_embedding.weight"}
        jobs: list[tuple[str, str, Any]] = []  # (prefix, op_kind, payload)

        # 1) Decoder layers (fusing QKV, gate_up, and packing 64-expert MoE banks).
        for layer_idx in range(num_layers):
            lp = f"model.layers.{layer_idx}"
            is_moe = n_experts > 0 and layer_idx >= first_dense and (layer_idx % moe_freq == 0)

            # Attention QKV & O
            qk, kk, vk, ok = (
                f"{lp}.self_attn.q_proj.weight",
                f"{lp}.self_attn.k_proj.weight",
                f"{lp}.self_attn.v_proj.weight",
                f"{lp}.self_attn.o_proj.weight",
            )
            consumed_keys.update({qk, kk, vk, ok})
            qkv_w = torch.cat((sf.get_tensor(qk), sf.get_tensor(kk), sf.get_tensor(vk)), dim=0).contiguous()
            o_w = sf.get_tensor(ok)

            if variant == "bf16":
                out_tensors[f"{lp}.self_attn.qkv_proj.weight"] = qkv_w.to(torch.bfloat16)
                out_tensors[f"{lp}.self_attn.o_proj.weight"] = o_w.to(torch.bfloat16)
            else:
                jobs.append((f"{lp}.self_attn.qkv_proj", "int8_convrot_256", qkv_w))
                jobs.append((f"{lp}.self_attn.o_proj", "int8_convrot_256", o_w))

            # MLP / MoE
            if not is_moe:
                gk, uk, dk = f"{lp}.mlp.gate_proj.weight", f"{lp}.mlp.up_proj.weight", f"{lp}.mlp.down_proj.weight"
                consumed_keys.update({gk, uk, dk})
                gu_w = torch.cat((sf.get_tensor(gk), sf.get_tensor(uk)), dim=0).contiguous()
                dn_w = sf.get_tensor(dk)
                if variant == "bf16":
                    out_tensors[f"{lp}.mlp.gate_up_proj.weight"] = gu_w.to(torch.bfloat16)
                    out_tensors[f"{lp}.mlp.down_proj.weight"] = dn_w.to(torch.bfloat16)
                else:
                    jobs.append((f"{lp}.mlp.gate_up_proj", "int8_convrot_256", gu_w))
                    if dn_w.shape[1] % 256 == 0:
                        jobs.append((f"{lp}.mlp.down_proj", "int8_convrot_256", dn_w))
                    elif dn_w.shape[1] % 64 == 0:
                        jobs.append((f"{lp}.mlp.down_proj", "int8_convrot_64", dn_w))
                    else:
                        out_tensors[f"{lp}.mlp.down_proj.weight"] = dn_w.to(torch.bfloat16)
            else:
                # Router stays BF16 (protected).
                rk = f"{lp}.mlp.gate.weight"
                consumed_keys.add(rk)
                out_tensors[rk] = sf.get_tensor(rk).to(torch.bfloat16)

                # Shared experts
                sgk = f"{lp}.mlp.shared_experts.gate_proj.weight"
                suk = f"{lp}.mlp.shared_experts.up_proj.weight"
                sdk = f"{lp}.mlp.shared_experts.down_proj.weight"
                if sgk in all_keys:
                    consumed_keys.update({sgk, suk, sdk})
                    sgu = torch.cat((sf.get_tensor(sgk), sf.get_tensor(suk)), dim=0).contiguous()
                    sdn = sf.get_tensor(sdk)
                    if variant == "bf16":
                        out_tensors[f"{lp}.mlp.shared_experts.gate_up_proj.weight"] = sgu.to(torch.bfloat16)
                        out_tensors[f"{lp}.mlp.shared_experts.down_proj.weight"] = sdn.to(torch.bfloat16)
                    else:
                        jobs.append((f"{lp}.mlp.shared_experts.gate_up_proj", "int8_convrot_256", sgu))
                        jobs.append((f"{lp}.mlp.shared_experts.down_proj", "int8_convrot_256", sdn))

                # Routed experts -> 3D banks
                gu_bank = []
                dn_bank = []
                for e in range(n_experts):
                    eg = f"{lp}.mlp.experts.{e}.gate_proj.weight"
                    eu = f"{lp}.mlp.experts.{e}.up_proj.weight"
                    ed = f"{lp}.mlp.experts.{e}.down_proj.weight"
                    consumed_keys.update({eg, eu, ed})
                    gu_bank.append(torch.cat((sf.get_tensor(eg), sf.get_tensor(eu)), dim=0))
                    d_t = sf.get_tensor(ed)
                    if pad_moe_down:
                        d_t = _pad_last_dim_to_multiple(d_t, 256)
                    dn_bank.append(d_t)

                gu_3d = torch.stack(gu_bank, dim=0).contiguous()
                dn_3d = torch.stack(dn_bank, dim=0).contiguous()
                del gu_bank, dn_bank

                if variant == "bf16":
                    out_tensors[f"{lp}.mlp.experts.gate_up_proj.weight"] = gu_3d.to(torch.bfloat16)
                    out_tensors[f"{lp}.mlp.experts.down_proj.weight"] = dn_3d.to(torch.bfloat16)
                elif variant == "hybrid_w4a8":
                    jobs.append((f"{lp}.mlp.experts.gate_up_proj", "moe_w4a8", gu_3d))
                    jobs.append((f"{lp}.mlp.experts.down_proj", "moe_w4a8", dn_3d))
                elif variant == "quality_w6a8":
                    jobs.append((f"{lp}.mlp.experts.gate_up_proj", "moe_w6a8", gu_3d))
                    jobs.append((f"{lp}.mlp.experts.down_proj", "moe_w6a8", dn_3d))
                elif variant == "int8_convrot":
                    jobs.append((f"{lp}.mlp.experts.gate_up_proj", "moe_int8_convrot", gu_3d))
                    jobs.append((f"{lp}.mlp.experts.down_proj", "moe_int8_convrot", dn_3d))
                else:
                    raise ValueError(f"Unknown variant: {variant!r}")

        # 2) Embeddings & lm_head
        consumed_keys.update({"model.embed_tokens.weight", "lm_head.weight"})
        embed_w = sf.get_tensor("model.embed_tokens.weight")
        lm_w = sf.get_tensor("lm_head.weight")
        if variant == "bf16":
            out_tensors["model.embed_tokens.weight"] = embed_w.to(torch.bfloat16)
            out_tensors["lm_head.weight"] = lm_w.to(torch.bfloat16)
        else:
            jobs.append(("model.embed_tokens", "int8_plain", embed_w))
            if variant == "int8_convrot":
                jobs.append(("lm_head", "int8_convrot_256", lm_w))
            elif variant == "hybrid_w4a8" and lm_head_w4a8:
                jobs.append(("lm_head", "w4a8", lm_w))
            else:
                jobs.append(("lm_head", "w6a8", lm_w))

        # 3) Vision tower + remaining norms/convs/projector/specials
        for key in sorted(all_keys - consumed_keys):
            tensor = sf.get_tensor(key)
            if variant != "bf16" and _is_vision_quantizable_linear(key, tensor):
                jobs.append((key[: -len(".weight")], "int8_convrot_256", tensor))
            else:
                out_tensors[key] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor

    # Execute quantization jobs in parallel across all selected devices (e.g. Kaggle 2x T4).
    if jobs:
        def _run_job(idx_and_job):
            idx, (prefix, kind, tensor) = idx_and_job
            dev = devices[idx % len(devices)]
            if kind == "int8_convrot_256":
                res = quantize_linear_int8(tensor, dev, convrot=True, convrot_groupsize=256, use_pure=use_pure)
            elif kind == "int8_convrot_64":
                res = quantize_linear_int8(tensor, dev, convrot=True, convrot_groupsize=64, use_pure=use_pure)
            elif kind == "int8_plain":
                res = quantize_linear_int8(tensor, dev, convrot=False, convrot_groupsize=256, use_pure=use_pure)
            elif kind == "w4a8":
                res = quantize_linear_wxa8(tensor, dev, bits=4, use_pure=use_pure)
            elif kind == "w6a8":
                res = quantize_linear_wxa8(tensor, dev, bits=6, use_pure=use_pure)
            elif kind == "moe_w4a8":
                res = quantize_moe_bank(tensor, dev, mode="w4a8", use_pure=use_pure)
            elif kind == "moe_w6a8":
                res = quantize_moe_bank(tensor, dev, mode="w6a8", use_pure=use_pure)
            elif kind == "moe_int8_convrot":
                res = quantize_moe_bank(tensor, dev, mode="int8_convrot", use_pure=use_pure)
            else:
                raise ValueError(f"Unknown job kind: {kind!r}")
            return prefix, res

        max_workers = max(1, len(devices))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for prefix, res in pool.map(_run_job, enumerate(jobs)):
                for suffix, val in res.items():
                    out_tensors[f"{prefix}.{suffix}"] = val
        del jobs
        gc.collect()
        for d in devices:
            if d.type == "cuda":
                torch.cuda.empty_cache()

    # Embed tokenizer and config directly inside the single safetensors file.
    out_tensors["tokenizer_json"] = encode_json_u8(tokenizer_str)
    out_tensors["config_json"] = encode_json_u8(cfg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".safetensors.tmp")
    metadata = {
        "format": "pt",
        "unlimited_svg_native_version": "1",
        "unlimited_svg_variant": variant,
        "source_repo": DEFAULT_SOURCE_REPO,
    }
    save_file(out_tensors, str(tmp_path), metadata=metadata)
    tmp_path.replace(output_path)

    size_bytes = output_path.stat().st_size
    elapsed = time.perf_counter() - t0
    summary = {
        "variant": variant,
        "path": str(output_path),
        "num_tensors": len(out_tensors),
        "size_gb": round(size_bytes / (1024 ** 3), 3),
        "elapsed_s": round(elapsed, 2),
        "moe_down_in_features": cfg["moe_down_in_features"],
    }
    del out_tensors
    gc.collect()
    return summary


def resolve_devices(spec: str) -> list[torch.device]:
    if spec == "cpu":
        return [torch.device("cpu")]
    if spec == "auto":
        if torch.cuda.is_available():
            return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        return [torch.device("cpu")]
    return [torch.device(tok.strip()) for tok in spec.split(",") if tok.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize & package baidu/Unlimited-SVG for ComfyUI.")
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory with model*.safetensors, config.json, tokenizer.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory where output .safetensors files are written")
    parser.add_argument(
        "--variants",
        type=str,
        default="hybrid_w4a8,quality_w6a8,int8_convrot,bf16",
        help="Comma-separated subset of: hybrid_w4a8, quality_w6a8, int8_convrot, bf16",
    )
    parser.add_argument("--devices", type=str, default="auto", help="'auto', 'cpu', or comma-separated devices e.g. 'cuda:0,cuda:1'")
    parser.add_argument("--lm-head-w4a8", action="store_true", help="Quantize lm_head to W4A8 instead of W6A8 in hybrid_w4a8")
    parser.add_argument("--pure-pytorch", action="store_true", help="Force pure-PyTorch bit-exact codecs even if comfy_kitchen is installed")
    args = parser.parse_args()

    devices = resolve_devices(args.devices)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    print(f"Using devices: {[str(d) for d in devices]} | comfy_kitchen={_HAS_CK} | pure_pytorch={args.pure_pytorch}")

    reports = []
    for variant in variants:
        if variant not in VARIANT_FILENAMES:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {list(VARIANT_FILENAMES)}")
        out_file = args.output_dir / VARIANT_FILENAMES[variant]
        print(f"\n=== Building {variant} -> {out_file.name} ===")
        rep = build_variant(
            source_dir=args.source_dir,
            output_path=out_file,
            variant=variant,
            devices=devices,
            lm_head_w4a8=args.lm_head_w4a8,
            use_pure=args.pure_pytorch,
        )
        print(json.dumps(rep, indent=2))
        reports.append(rep)

    (args.output_dir / "conversion_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
