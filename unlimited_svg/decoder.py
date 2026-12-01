"""Native ComfyUI DeepSeek-V2 non-MLA MoE decoder for Unlimited-SVG.

Uses ComfyUI mixed_precision_ops, comfy_kitchen fused INT8 / W4A8 / W6A8 kernels,
in-place split-half RoPE, and an optional CUDA-graphable GPU-indexed Triton
6-expert MoE decode path with zero CPU-GPU routing synchronizations.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops
from comfy.ldm.modules.attention import optimized_attention_for_device
from comfy.quant_ops import QuantizedTensor

try:
    import comfy_kitchen as _ck
    from comfy_kitchen.tensor.w4a8_int8 import w4a8_int8_linear as _w4a8_int8_linear
except ImportError:
    _ck = None
    _w4a8_int8_linear = None

from .config import UnlimitedSVGConfig
from .deepencoder import DeepEncoder
from .kernels_triton import (
    triton_moe_decode,
    triton_moe_supported,
)

_GROUPED_INT8_FORMATS = {"asym_w4a8_int8", "w3a8_int8", "w5a8_int8", "w6a8_int8"}


def _layout_supports_fast_cuda(layout_cls: str, device: torch.device) -> bool:
    if _ck is None or device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    if layout_cls == "AsymW4A8Int8Layout":
        return _w4a8_int8_linear is not None and cap >= (8, 0)
    if layout_cls == "TensorWiseINT8Layout":
        return cap >= (7, 5)
    return False


def build_unlimited_svg_ops(
    quantization: dict[str, Any] | None,
    dtype: torch.dtype,
    compute_mode: str = "fast_quantized",
):
    """Build mixed_precision_ops subclass with optimized MoEExperts banks."""
    full_precision_mm = compute_mode == "full_precision_mm"
    base = comfy.ops.mixed_precision_ops(quantization or {}, dtype, full_precision_mm=full_precision_mm)

    class UnlimitedMoEExperts(base.MoEExperts):
        comfy_gemv_optimized = not full_precision_mm

        def _load_from_state_dict(self, state_dict, prefix, *args):
            config = state_dict.get(f"{prefix}comfy_quant")
            format_name = json.loads(config.detach().cpu().numpy().tobytes())["format"] if config is not None else None
            scale = state_dict.get(f"{prefix}weight_scale")
            if format_name in _GROUPED_INT8_FORMATS or (format_name == "int8_tensorwise" and scale is not None and scale.ndim == 3):
                for name in ("weight", "weight_scale", "weight_s_rel", "weight_s_channel"):
                    tensor = state_dict.get(f"{prefix}{name}")
                    if tensor is not None and tensor.ndim > 1 and tensor.shape[0] == self.num_experts:
                        state_dict[f"{prefix}{name}"] = tensor.reshape(self.num_experts * tensor.shape[1], *tensor.shape[2:])
                self._orig_shape = (self.num_experts * self.out_features, self.in_features)
            return super()._load_from_state_dict(state_dict, prefix, *args)

        def _bank_rows(self, weight: QuantizedTensor, first: int, last: int) -> QuantizedTensor:
            params = weight._params
            rows = slice(first * self.out_features, last * self.out_features)
            per_row = {}
            for field in dataclasses.fields(params):
                value = getattr(params, field.name)
                if not torch.is_tensor(value):
                    continue
                if value.ndim >= 1 and value.shape[0] == weight._qdata.shape[0]:
                    per_row[field.name] = value[rows]
                elif field.name == "correction" and value.ndim == 2 and value.shape[1] == weight._qdata.shape[0]:
                    per_row[field.name] = value[:, rows]
            shape = ((last - first) * self.out_features, self.in_features)
            return QuantizedTensor(weight._qdata[rows], weight._layout_cls, dataclasses.replace(params, orig_shape=shape, **per_row))

        def _expert_qt_from(self, weight: QuantizedTensor, index: int) -> QuantizedTensor:
            if weight._qdata.ndim == 1 and getattr(weight._params, "mma_packed", False):
                params = weight._params
                num_slots = params.s_channel.numel() // self.out_features
                expert_bytes = weight._qdata.numel() // num_slots
                r0 = index * self.out_features
                r1 = r0 + self.out_features
                shape = (self.out_features, self.in_features)
                new_params = dataclasses.replace(params, orig_shape=shape, s_channel=params.s_channel[r0:r1])
                return QuantizedTensor(
                    weight._qdata[index * expert_bytes : (index + 1) * expert_bytes],
                    weight._layout_cls,
                    new_params,
                )
            if weight._qdata.ndim == 2:
                return self._bank_rows(weight, index, index + 1)
            params = weight._params
            per_expert = {
                field.name: value[index]
                for field in dataclasses.fields(params)
                if field.name in {"scale", "s_channel", "block_scale"}
                and torch.is_tensor(value := getattr(params, field.name))
                and value.ndim >= 1
                and value.shape[0] == self.num_experts
            }
            shape = (self.out_features, self.in_features)
            return QuantizedTensor(weight._qdata[index], weight._layout_cls, dataclasses.replace(params, orig_shape=shape, **per_expert))

        def _build_fast_bank(self, weight, bias, inputs):
            if full_precision_mm or not isinstance(weight, QuantizedTensor):
                return None
            if getattr(self, "comfy_force_forward", False) or getattr(self, "comfy_force_cast_weights", False):
                return None
            if len(getattr(self, "weight_function", ())) > 0 or len(getattr(self, "bias_function", ())) > 0:
                return None
            if inputs.ndim != 2 or not _layout_supports_fast_cuda(weight._layout_cls, inputs.device):
                return None
            params = weight._params
            if getattr(params, "transposed", False) or getattr(params, "tiled", False):
                return None
            if weight._layout_cls == "AsymW4A8Int8Layout":
                mma_packed = bool(getattr(params, "mma_packed", False))
                if mma_packed:
                    if weight._qdata.ndim != 1 or weight._qdata.numel() % self.num_experts != 0:
                        return None
                    return {
                        "layout": "w4a8",
                        "mma_packed": True,
                        "expert_bytes": weight._qdata.numel() // self.num_experts,
                        "decode_lut": getattr(params, "decode_lut", None),
                        "qdata": weight._qdata,
                        "s_rel": params.scale,
                        "s_channel": params.s_channel,
                        "codebook": params.codebook,
                        "correction": None,
                        "group_size": params.group_size,
                        "convrot_groupsize": params.convrot_groupsize,
                        "bias": bias,
                    }
                if weight._qdata.ndim != 2:
                    return None
                return {
                    "layout": "w4a8",
                    "mma_packed": False,
                    "expert_bytes": 0,
                    "decode_lut": None,
                    "qdata": weight._qdata,
                    "s_rel": params.scale,
                    "s_channel": params.s_channel,
                    "codebook": params.codebook,
                    "correction": params.correction,
                    "group_size": params.group_size,
                    "convrot_groupsize": params.convrot_groupsize,
                    "bias": bias,
                }
            if weight._layout_cls == "TensorWiseINT8Layout" and weight._qdata.ndim == 2:
                return {
                    "layout": "int8",
                    "qdata": weight._qdata,
                    "scale": params.scale,
                    "convrot": bool(getattr(params, "convrot", False)),
                    "convrot_groupsize": int(getattr(params, "convrot_groupsize", 256)),
                    "bias": bias,
                }
            return None

        @contextlib.contextmanager
        def bank_resident(self, inputs):
            with self._cast_bank(inputs) as (weight, bias):
                fast_bank = self._build_fast_bank(weight, bias, inputs)
                self._resident_bank = (weight, bias, fast_bank)
                try:
                    yield self
                finally:
                    self._resident_bank = None

        def _fast_linear(self, fast_bank, inputs: torch.Tensor, index: int, input_act: str | None = None) -> torch.Tensor:
            r0 = index * self.out_features
            r1 = r0 + self.out_features
            bias = fast_bank["bias"]
            expert_bias = comfy.ops.cast_to_input(bias[index], inputs, copy=False) if bias is not None else None
            if fast_bank["layout"] == "w4a8":
                if fast_bank["mma_packed"]:
                    b0 = index * fast_bank["expert_bytes"]
                    b1 = b0 + fast_bank["expert_bytes"]
                    return _w4a8_int8_linear(
                        inputs,
                        fast_bank["qdata"][b0:b1],
                        fast_bank["s_rel"],
                        fast_bank["s_channel"][r0:r1],
                        codebook=fast_bank["codebook"],
                        correction=None,
                        bias=expert_bias,
                        group_size=fast_bank["group_size"],
                        convrot_groupsize=fast_bank["convrot_groupsize"],
                        out_dtype=inputs.dtype,
                        mma_packed=True,
                        input_act=input_act,
                        decode_lut=fast_bank["decode_lut"],
                    )
                correction = fast_bank["correction"]
                sub_corr = correction[:, r0:r1] if correction is not None else None
                return _w4a8_int8_linear(
                    inputs,
                    fast_bank["qdata"][r0:r1],
                    fast_bank["s_rel"][r0:r1],
                    fast_bank["s_channel"][r0:r1],
                    codebook=fast_bank["codebook"],
                    correction=sub_corr,
                    bias=expert_bias,
                    group_size=fast_bank["group_size"],
                    convrot_groupsize=fast_bank["convrot_groupsize"],
                    out_dtype=inputs.dtype,
                    input_act=input_act,
                )
            scale = fast_bank["scale"]
            sub_scale = scale[r0:r1] if scale.ndim >= 1 else scale
            return _ck.int8_linear(
                inputs,
                fast_bank["qdata"][r0:r1],
                sub_scale,
                expert_bias,
                inputs.dtype,
                convrot=fast_bank["convrot"],
                convrot_groupsize=fast_bank["convrot_groupsize"],
                input_act=input_act,
            )

        def expert_linear(self, inputs: torch.Tensor, index: int) -> torch.Tensor:
            resident = self._resident_bank
            if resident is not None:
                weight, bias, fast_bank = resident
                if fast_bank is not None:
                    return self._fast_linear(fast_bank, inputs, index, input_act=None)
                return self._plain_linear(inputs, weight, bias, index)
            with self._cast_bank(inputs) as (weight, bias):
                return self._plain_linear(inputs, weight, bias, index)

        def _plain_linear(self, inputs: torch.Tensor, weight, bias, index: int) -> torch.Tensor:
            if isinstance(weight, QuantizedTensor):
                w = self._expert_qt_from(weight, index).dequantize().to(inputs.dtype)
            elif weight.ndim == 2:
                r0 = index * self.out_features
                w = comfy.ops.cast_to_input(weight[r0 : r0 + self.out_features], inputs, copy=False)
            else:
                w = comfy.ops.cast_to_input(weight[index], inputs, copy=False)
            b = comfy.ops.cast_to_input(bias[index], inputs, copy=False) if bias is not None else None
            return F.linear(inputs, w, b)

    class UnlimitedSVGOps(base):
        MoEExperts = UnlimitedMoEExperts

    return UnlimitedSVGOps


def build_rope_tables(max_seq_len: int, head_dim: int, theta: float, device: torch.device) -> torch.Tensor:
    """Build split-half RoPE 2x2 rotation matrices [max_seq_len, head_dim // 2, 2, 2] in FP32.

    Matches `comfy_kitchen.apply_rope_split_half_` and LlamaAttention split-half RoPE exactly.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [S, D/2]
    c = freqs.cos()
    s = freqs.sin()
    # [[cos, -sin], [sin, cos]]
    row0 = torch.stack((c, -s), dim=-1)
    row1 = torch.stack((s, c), dim=-1)
    return torch.stack((row0, row1), dim=-2).contiguous()


def apply_split_half_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply split-half RoPE matching LlamaAttention via comfy_kitchen in-place kernel when available.

    q, k: [B, H, S, D]; freqs_cis: [S, D//2, 2, 2] (FP32).
    """
    fc = freqs_cis.unsqueeze(0).unsqueeze(0)  # [1, 1, S, D//2, 2, 2]
    if _ck is not None and q.is_cuda and hasattr(_ck, "apply_rope_split_half_"):
        q = q.contiguous()
        k = k.contiguous()
        if not torch.is_grad_enabled() and not q.requires_grad and not k.requires_grad:
            _ck.apply_rope_split_half_(q, k, fc)
            return q, k
        return _ck.apply_rope_split_half(q, k, fc)

    half = q.shape[-1] // 2
    c = fc[..., 0, 0]
    s = fc[..., 1, 0]
    qf = q.float()
    kf = k.float()
    q0, q1 = qf[..., :half], qf[..., half:]
    k0, k1 = kf[..., :half], kf[..., half:]
    q_out = torch.cat((q0 * c - q1 * s, q1 * c + q0 * s), dim=-1).to(q.dtype)
    k_out = torch.cat((k0 * c - k1 * s, k1 * c + k0 * s), dim=-1).to(k.dtype)
    return q_out, k_out


class UnlimitedSVGAttention(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, layer_idx: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.qkv_proj = operations.Linear(self.hidden_size, 3 * self.hidden_size, bias=False, device=device, dtype=dtype)
        self.o_proj = operations.Linear(self.hidden_size, self.hidden_size, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache=None,
        norm: Optional[nn.Module] = None,
        residual: Optional[torch.Tensor] = None,
        tree_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, s, d = x.shape
        if norm is not None:
            qkv = comfy.ops.linear_input_act(self.qkv_proj, x, "rms_norm", norm.weight, norm.eps)
            if qkv is NotImplemented:
                qkv = self.qkv_proj(norm(x))
        else:
            qkv = self.qkv_proj(x)

        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_split_half_rope(q, k, freqs_cis)

        if kv_cache is not None:
            out = kv_cache.update_and_attend(self.layer_idx, q, k, v, tree_mask=tree_mask)
        else:
            attn_fn = optimized_attention_for_device(x.device, mask=s > 1, small_input=s <= 8)
            causal_mask = None
            if s > 1:
                causal_mask = torch.full((s, s), torch.finfo(q.dtype).min / 4, device=q.device, dtype=q.dtype).triu_(1)
            out = attn_fn(q, k, v, self.num_heads, mask=causal_mask, skip_reshape=True)

        proj = self.o_proj(out)
        return (residual + proj) if residual is not None else proj


class UnlimitedSVGDenseMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_up_proj = operations.Linear(hidden_size, 2 * intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = operations.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        norm: Optional[nn.Module] = None,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if norm is not None:
            combined = comfy.ops.linear_input_act(self.gate_up_proj, x, "rms_norm", norm.weight, norm.eps)
            if combined is NotImplemented:
                combined = self.gate_up_proj(norm(x))
        else:
            combined = self.gate_up_proj(x)

        if self.intermediate_size % 256 == 0:
            out = comfy.ops.linear_input_act(self.down_proj, combined, "swiglu")
            if out is not NotImplemented:
                return (residual + out) if residual is not None else out

        gate, up = combined.chunk(2, dim=-1)
        act = F.silu(gate) * up
        out = self.down_proj(act)
        return (residual + out) if residual is not None else out


class UnlimitedSVGMoE(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.norm_topk_prob = bool(config.norm_topk_prob)
        self.scoring_func = config.scoring_func
        self.moe_intermediate_size = config.moe_intermediate_size
        self.moe_down_in_features = config.moe_down_in_features
        self.pad_down = self.moe_down_in_features - self.moe_intermediate_size

        self.gate = operations.Linear(config.hidden_size, config.n_routed_experts, bias=False, device=device, dtype=dtype)
        self.experts = nn.Module()
        self.experts.gate_up_proj = operations.MoEExperts(
            num_experts=config.n_routed_experts,
            in_features=config.hidden_size,
            out_features=2 * config.moe_intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.experts.down_proj = operations.MoEExperts(
            num_experts=config.n_routed_experts,
            in_features=config.moe_down_in_features,
            out_features=config.hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.shared_experts = (
            UnlimitedSVGDenseMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_intermediate_size,
                device=device,
                dtype=dtype,
                operations=operations,
            )
            if config.n_shared_experts > 0
            else None
        )

    def _route(self, x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Router always runs in FP32 to match upstream MoEGate exactly.
        gate_w = comfy.ops.cast_to_input(self.gate.weight, x_2d).float()
        logits = F.linear(x_2d.float(), gate_w, None)
        if self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1, dtype=torch.float32)
        elif self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        else:
            raise NotImplementedError(f"Unsupported MoE scoring_func: {self.scoring_func!r}")
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        if self.routed_scaling_factor != 1.0:
            topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight

    def forward(
        self,
        x: torch.Tensor,
        use_triton_moe: bool = True,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        m = x_2d.shape[0]
        topk_idx, topk_weight = self._route(x_2d)

        # Fast path 1: CUDA-graphable, zero-sync GPU-indexed Triton grouped MoE decode (M <= 8).
        if (
            use_triton_moe
            and m <= 8
            and x_2d.is_cuda
            and triton_moe_supported(self.experts.gate_up_proj, self.experts.down_proj, x_2d)
        ):
            y = triton_moe_decode(
                x_2d,
                topk_idx,
                topk_weight,
                self.experts.gate_up_proj,
                self.experts.down_proj,
                self.moe_intermediate_size,
            ).view(*orig_shape)
        else:
            y = self._forward_sorted_experts(x_2d, topk_idx, topk_weight).view(*orig_shape)

        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y

    def _forward_sorted_experts(
        self,
        x_2d: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill / fallback MoE dispatch via ComfyUI MoEExperts resident banks."""
        num_tokens, hidden = x_2d.shape
        flat_idx = topk_idx.reshape(-1)
        order = flat_idx.argsort()
        sorted_expert_ids = flat_idx[order]
        token_ids = order // self.top_k
        sorted_x = x_2d.index_select(0, token_ids)

        counts = torch.bincount(sorted_expert_ids, minlength=self.num_experts).tolist()
        out_sorted = torch.empty_like(sorted_x)

        with (
            self.experts.gate_up_proj.bank_resident(sorted_x) as gate_up_bank,
            self.experts.down_proj.bank_resident(sorted_x) as down_bank,
        ):
            start = 0
            for exp_id, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                end = start + cnt
                inp = sorted_x[start:end]
                gu = gate_up_bank.expert_linear(inp, exp_id)
                gate, up = gu.chunk(2, dim=-1)
                act = F.silu(gate) * up
                if self.pad_down > 0:
                    act = F.pad(act, (0, self.pad_down))
                out_sorted[start:end] = down_bank.expert_linear(act, exp_id)
                start = end

        unsorted = torch.empty_like(out_sorted)
        unsorted.index_copy_(0, order, out_sorted)
        weighted = unsorted.view(num_tokens, self.top_k, hidden).float() * topk_weight.unsqueeze(-1)
        return weighted.sum(dim=1).to(x_2d.dtype)


class UnlimitedSVGDecoderLayer(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, layer_idx: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = config.is_moe_layer(layer_idx)
        self.input_layernorm = operations.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.self_attn = UnlimitedSVGAttention(config, layer_idx, device=device, dtype=dtype, operations=operations)
        self.post_attention_layernorm = operations.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        if self.is_moe:
            self.mlp = UnlimitedSVGMoE(config, device=device, dtype=dtype, operations=operations)
        else:
            self.mlp = UnlimitedSVGDenseMLP(
                config.hidden_size,
                config.intermediate_size,
                device=device,
                dtype=dtype,
                operations=operations,
            )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache=None,
        tree_mask: Optional[torch.Tensor] = None,
        use_triton_moe: bool = True,
    ) -> torch.Tensor:
        x = self.self_attn(
            x,
            freqs_cis=freqs_cis,
            kv_cache=kv_cache,
            norm=self.input_layernorm,
            residual=x,
            tree_mask=tree_mask,
        )
        if self.is_moe:
            h = self.post_attention_layernorm(x)
            return x + self.mlp(h, use_triton_moe=use_triton_moe)
        return self.mlp(x, norm=self.post_attention_layernorm, residual=x)


class UnlimitedSVGModel(nn.Module):
    """Unified Unlimited-SVG multimodal model (DeepEncoder + DeepSeek-V2 MoE decoder)."""

    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.embed_tokens = operations.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                UnlimitedSVGDecoderLayer(config, i, device=device, dtype=dtype, operations=operations)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = operations.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)

        # DeepEncoder submodules sit directly on `self` to match checkpoint prefixes:
        # `model.sam_model.*`, `model.vision_model.*`, `model.projector.*`, `model.image_newline`, `model.view_seperator`.
        enc = DeepEncoder(config, device=device, dtype=dtype, operations=operations)
        self.sam_model = enc.sam_model
        self.vision_model = enc.vision_model
        self.projector = enc.projector
        self.image_newline = enc.image_newline
        self.view_seperator = enc.view_seperator

    def encode_image(self, image_ori: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        sam_feat = self.sam_model(image_ori, use_triton=use_triton)
        clip_feat = self.vision_model(sam_feat)
        fused = torch.cat((clip_feat[:, 1:], sam_feat.flatten(2).transpose(1, 2)), dim=-1)
        projected = self.projector(fused)
        b, hw, dim = projected.shape
        side = int(hw ** 0.5)
        grid = projected.view(b, side, side, dim)
        newline = comfy.ops.cast_to_input(self.image_newline, grid).view(1, 1, 1, dim).expand(b, side, 1, dim)
        grid_nl = torch.cat((grid, newline), dim=2).reshape(b, side * (side + 1), dim)
        sep = comfy.ops.cast_to_input(self.view_seperator, grid_nl).view(1, 1, dim).expand(b, 1, dim)
        return torch.cat((grid_nl, sep), dim=1)

    def embed_ids(self, input_ids: torch.Tensor, out_dtype: torch.dtype, cpu_embed: bool = False) -> torch.Tensor:
        if cpu_embed and self.embed_tokens.weight.device.type == "cpu":
            rows = self.embed_tokens.host_rows(input_ids.cpu(), out_dtype=out_dtype)
            return rows.to(device=input_ids.device, non_blocking=True)
        return self.embed_tokens(input_ids, out_dtype=out_dtype)

    def forward_decoder(
        self,
        hidden_states: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache=None,
        tree_mask: Optional[torch.Tensor] = None,
        use_triton_moe: bool = True,
    ) -> torch.Tensor:
        x = hidden_states
        for layer in self.layers:
            x = layer(
                x,
                freqs_cis=freqs_cis,
                kv_cache=kv_cache,
                tree_mask=tree_mask,
                use_triton_moe=use_triton_moe,
            )
        return self.norm(x)


class UnlimitedSVGForCausalLM(nn.Module):
    """Top-level Unlimited-SVG CausalLM matching exact safetensors root keys (`model.*`, `lm_head.*`)."""

    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.model = UnlimitedSVGModel(config, device=device, dtype=dtype, operations=operations)
        self.lm_head = operations.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)
        self.lm_head.comfy_gemv_optimized = True

    def project_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def optimize_resident_weights_for_gemv(self, pack_moe: bool = False) -> None:
        """Pack eligible resident CUDA W4A8/W6A8 weights into 16-row MMA slabs in place."""
        if _ck is None:
            return
        from comfy_kitchen.tensor import AsymW4A8Int8Layout

        for name, module in self.named_modules():
            if not getattr(module, "comfy_gemv_optimized", False):
                continue
            if (not pack_moe) and ".experts." in name:
                continue
            w = getattr(module, "weight", None)
            if not isinstance(w, QuantizedTensor) or w._layout_cls != "AsymW4A8Int8Layout":
                continue
            if getattr(w._params, "mma_packed", False) or not w._qdata.is_cuda:
                continue
            q, s = w._qdata, w._params.scale
            if s.dtype != torch.float8_e4m3fn or w._params.group_size != 16 or w._params.convrot_groupsize != 256:
                continue
            n, k = w._params.orig_shape
            if n % 16 != 0 or k % 256 != 0:
                continue
            # Build a contiguous byte backing buffer so optimize_for_gemv packs in place.
            buf = torch.empty(q.nbytes + s.nbytes, dtype=torch.uint8, device=q.device)
            buf[: q.nbytes].copy_(q.view(torch.uint8).reshape(-1))
            buf[q.nbytes :].copy_(s.view(torch.uint8).reshape(-1))
            q2 = buf[: q.nbytes].view(torch.int8).view_as(q)
            s2 = buf[q.nbytes :].view(torch.float8_e4m3fn).view_as(s)
            qt2 = QuantizedTensor(q2, w._layout_cls, dataclasses.replace(w._params, scale=s2))
            packed = AsymW4A8Int8Layout.optimize_for_gemv(qt2, buf)
            if getattr(packed._params, "mma_packed", False):
                module.weight = nn.Parameter(packed, requires_grad=False)
