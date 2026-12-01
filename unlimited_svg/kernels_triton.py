"""Fused Triton kernels for Unlimited-SVG (with pure PyTorch/comfy_kitchen fallbacks).

Provides three targeted GPU kernels that close the remaining bottlenecks:
1. `sam_decomposed_rel_pos_attention`: FlashAttention-2 with on-the-fly decomposed
   2D relative position bias (`rel_h + rel_w`), avoiding the 6.00 GiB dense bias matrix
   at 2048x2048.
2. `triton_moe_decode`: CUDA-graphable, zero-sync GPU-indexed grouped MoE decode for
   M <= 8 across comfy_kitchen W4A8, W6A8, INT8 (ConvRot or plain), and BF16 banks.
3. `triton_split_kv_flash_decode`: Split-KV FlashDecoding for head_dim=128 (and 32/64)
   supporting BF16, INT8, and FP8-E4M3 KV caches plus M=1..8 causal/tree verify.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from comfy.quant_ops import QuantizedTensor

try:
    import comfy_kitchen as _ck
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    from comfy_kitchen.tensor.w4a8_packed import default_w4a8_codebook
except ImportError:
    _ck = None
    _build_hadamard = None
    _rotate_activation = None
    default_w4a8_codebook = None

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

# 1 KiB L1-resident float8_e4m3fn -> float32 LUT so Ampere (SM 8.0/8.6) Triton kernels
# decode FP8 e4m3fn group scales and FP8 KV entries without requiring SM 8.9+ fp8e4nv PTX.
_E4M3_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _e4m3_fp32_lut(device: torch.device) -> torch.Tensor:
    lut = _E4M3_LUT_CACHE.get(device)
    if lut is None:
        raw = torch.arange(256, dtype=torch.uint8, device="cpu")
        lut = raw.view(torch.float8_e4m3fn).float().to(device=device).contiguous()
        _E4M3_LUT_CACHE[device] = lut
    return lut


def _launch_triton(jit_fn, grid, *args, **kwargs):
    """Launch a Triton JIT kernel safely under both native and cudaMallocAsync CUDA graph capture.

    Under PyTorch's ``cudaMallocAsync`` allocator (ComfyUI's default ``--cuda-malloc``),
    tensors allocated inside ``torch.cuda.graph()`` hold virtual graph-memory addresses
    that fail Triton's C launcher ``cuPointerGetAttribute`` validation. Passing the raw
    ``uint64`` data pointers of already-verified CUDA tensors to the compiled kernel takes
    Triton's ``PyLong`` fast path and records cleanly into the CUDA graph.
    """
    if (
        torch.cuda.is_current_stream_capturing()
        and hasattr(torch.cuda, "get_allocator_backend")
        and torch.cuda.get_allocator_backend() == "cudaMallocAsync"
    ):
        dev = torch.cuda.current_device()
        kernel = jit_fn.run(*args, grid=grid, warmup=True, **kwargs)
        cache_entry = getattr(jit_fn, "device_caches", {}).get(dev)
        if kernel is not None and cache_entry is not None and len(cache_entry) >= 5:
            binder = cache_entry[4]
            bound_args, _, _ = binder(*args, **kwargs)
            g = grid(bound_args) if callable(grid) else grid
            g0 = g[0]
            g1 = g[1] if len(g) > 1 else 1
            g2 = g[2] if len(g) > 2 else 1
            if hasattr(kernel, "result"):
                kernel = kernel.result()
            vals = []
            for idx, v in enumerate(bound_args.values()):
                if isinstance(v, torch.Tensor):
                    if not v.is_cuda:
                        raise ValueError(f"Pointer argument (at {idx}) must be a CUDA tensor")
                    vals.append(int(v.data_ptr()))
                else:
                    vals.append(v)
            stream = torch.cuda.current_stream(dev).cuda_stream
            lm = kernel.launch_metadata(g, stream, *bound_args.values())
            kernel.run(
                g0, g1, g2, stream, kernel.function, kernel.packed_metadata, lm,
                triton.knobs.runtime.launch_enter_hook,
                triton.knobs.runtime.launch_exit_hook,
                *vals,
            )
            return kernel
    return jit_fn[grid](*args, **kwargs)


# ==============================================================================
# 1. SAM Decomposed 2D Relative-Position FlashAttention
# ==============================================================================

def triton_sam_attn_available(q: torch.Tensor) -> bool:
    return (
        _TRITON_AVAILABLE
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and q.shape[-1] in (32, 64, 128)
    )


if _TRITON_AVAILABLE:

    @triton.jit
    def _sam_rel_pos_flash_kernel(
        Q_ptr, K_ptr, V_ptr, RH_ptr, RW_ptr, Out_ptr,
        stride_q_bh, stride_q_l, stride_q_d,
        stride_k_bh, stride_k_l, stride_k_d,
        stride_v_bh, stride_v_l, stride_v_d,
        stride_rh_bh, stride_rh_l, stride_rh_h,
        stride_rw_bh, stride_rw_l, stride_rw_w,
        stride_o_bh, stride_o_l, stride_o_d,
        L, H, W, sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < L

        q_ptrs = Q_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_l + offs_d[None, :] * stride_q_d
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, L, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L

            k_ptrs = K_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_l + offs_d[None, :] * stride_k_d
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

            kh = offs_n // W
            kw = offs_n % W
            rh = tl.load(
                RH_ptr + pid_bh * stride_rh_bh + offs_m[:, None] * stride_rh_l + kh[None, :] * stride_rh_h,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            rw = tl.load(
                RW_ptr + pid_bh * stride_rw_bh + offs_m[:, None] * stride_rw_l + kw[None, :] * stride_rw_w,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)

            qk = qk + rh + rw
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            l_ij = tl.sum(p, axis=1)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]

            v_ptrs = V_ptr + pid_bh * stride_v_bh + offs_n[:, None] * stride_v_l + offs_d[None, :] * stride_v_d
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            acc = acc + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = Out_ptr + pid_bh * stride_o_bh + offs_m[:, None] * stride_o_l + offs_d[None, :] * stride_o_d
        tl.store(o_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])


def sam_decomposed_rel_pos_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    h: int,
    w: int,
) -> torch.Tensor:
    """FlashAttention-2 with on-the-fly decomposed 2D relative position bias."""
    b, heads, seqlen, head_dim = q.shape
    bh = b * heads
    qf = q.reshape(bh, seqlen, head_dim).contiguous()
    kf = k.reshape(bh, seqlen, head_dim).contiguous()
    vf = v.reshape(bh, seqlen, head_dim).contiguous()
    rh = rel_h.reshape(bh, seqlen, h).contiguous()
    rw = rel_w.reshape(bh, seqlen, w).contiguous()
    out = torch.empty_like(qf)

    block_m = 64
    block_n = 64
    grid = (triton.cdiv(seqlen, block_m), bh)
    _launch_triton(
        _sam_rel_pos_flash_kernel, grid,
        qf, kf, vf, rh, rw, out,
        qf.stride(0), qf.stride(1), qf.stride(2),
        kf.stride(0), kf.stride(1), kf.stride(2),
        vf.stride(0), vf.stride(1), vf.stride(2),
        rh.stride(0), rh.stride(1), rh.stride(2),
        rw.stride(0), rw.stride(1), rw.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        seqlen, h, w, head_dim ** -0.5,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=4,
        num_stages=2,
    )
    return out.view(b, heads, seqlen, head_dim)


# ==============================================================================
# 2. GPU-Indexed Grouped MoE Decode Kernels (W4A8 / W6A8 / INT8 / BF16)
# ==============================================================================

def _bank_mode(bank) -> Optional[str]:
    """Classify an UnlimitedMoEExperts bank for Triton GPU-indexed decode."""
    w = getattr(bank, "weight", None)
    if w is None:
        return None
    if getattr(bank, "comfy_force_forward", False) or getattr(bank, "comfy_force_cast_weights", False):
        return None
    if len(getattr(bank, "weight_function", ())) > 0 or len(getattr(bank, "bias_function", ())) > 0:
        return None
    if getattr(bank, "bias", None) is not None:
        return None

    if isinstance(w, QuantizedTensor):
        if not w._qdata.is_cuda or getattr(w._params, "transposed", False) or getattr(w._params, "tiled", False):
            return None
        if w._layout_cls == "AsymW4A8Int8Layout":
            if getattr(w._params, "mma_packed", False) or w._qdata.ndim != 2:
                return None
            if w._params.correction is not None or w._params.group_size != 16:
                return None
            if w._params.scale.dtype != torch.float8_e4m3fn:
                return None
            k = bank.in_features
            cols = w._qdata.shape[1]
            bits = (cols * 8) // k if k > 0 else 0
            if bits == 4 and cols * 2 == k:
                return "w4a8"
            if bits == 6 and cols * 4 == k * 3:
                return "w6a8"
            return None
        if w._layout_cls == "TensorWiseINT8Layout" and w._qdata.ndim == 2:
            if w._params.scale.ndim not in (1, 2):
                return None
            return "int8_convrot" if getattr(w._params, "convrot", False) else "int8_plain"
        return None

    if torch.is_tensor(w) and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16):
        return "fp"
    return None


def triton_moe_supported(gate_up_bank, down_bank, x: torch.Tensor) -> bool:
    if not _TRITON_AVAILABLE or not x.is_cuda:
        return False
    m_gu = _bank_mode(gate_up_bank)
    m_dn = _bank_mode(down_bank)
    if m_gu is None or m_dn is None:
        return False
    if gate_up_bank.in_features % 64 != 0 or down_bank.in_features % 64 != 0:
        return False
    return True


def _quantize_input_once(x: torch.Tensor, convrot: bool, convrot_groupsize: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate (optional) and dynamically row-quantize x [M, K] -> (xq int8 [M, K], xs fp32 [M])."""
    m, k = x.shape
    if _ck is not None and x.is_cuda:
        if convrot:
            if convrot_groupsize == 256 and k % 256 == 0 and hasattr(_ck.backends.cuda, "quantize_int8_rowwise_convrot"):
                xq, xs = _ck.backends.cuda.quantize_int8_rowwise_convrot(x.contiguous(), convrot_groupsize)
                return xq, xs.reshape(m)
            h = _build_hadamard(convrot_groupsize, device=x.device, dtype=torch.float32)
            x_rot = _rotate_activation(x.float(), h, convrot_groupsize)
        else:
            x_rot = x.float()
    else:
        x_rot = x.float()

    amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    xs = (amax / 127.0).squeeze(-1)
    xq = (x_rot / xs.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).contiguous()
    return xq, xs.contiguous()


if _TRITON_AVAILABLE:

    @triton.jit
    def _moe_w4a8_gemv_kernel(
        X_ptr, XS_ptr, Q_ptr, SREL_ptr, SCH_ptr, CB_ptr, E4M3_LUT_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_q_row, stride_srel_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        xs = tl.load(XS_ptr + tok).to(tl.float32)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        # Process K in BLOCK_K=64 chunks (32 packed bytes = 4 groups of 16).
        half_bk: tl.constexpr = BLOCK_K // 2
        offs_b = tl.arange(0, half_bk)

        for k0 in range(0, K, BLOCK_K):
            # Load x_int8 [BLOCK_K] as even/odd pairs to match nibble packing (col 2j = low, 2j+1 = high).
            x_even = tl.load(X_ptr + tok * stride_x_m + k0 + offs_b * 2).to(tl.float32)
            x_odd = tl.load(X_ptr + tok * stride_x_m + k0 + offs_b * 2 + 1).to(tl.float32)

            # Load packed bytes [BLOCK_N, BLOCK_K // 2] as uint8.
            q_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + (k0 // 2) + offs_b[None, :]
            packed = tl.load(q_ptrs, mask=mask_n[:, None], other=0).to(tl.uint8).to(tl.int32)
            lo_idx = packed & 15
            hi_idx = (packed >> 4) & 15

            lo_cb = tl.load(CB_ptr + lo_idx).to(tl.float32)
            hi_cb = tl.load(CB_ptr + hi_idx).to(tl.float32)

            # Decode per-group FP8 e4m3fn scale via 1 KiB L1 LUT (SM 8.0+ compatible).
            g_offs = (k0 // 16) + (offs_b // 8)
            s_ptrs = SREL_ptr + row_ids[:, None] * stride_srel_row + g_offs[None, :]
            s_u8 = tl.load(s_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
            s_rel = tl.load(E4M3_LUT_ptr + s_u8)

            # Match comfy_kitchen exact rounded INT8 weight grid: clamp(round(cb * s_rel), -127, 127).
            w_even = tl.clamp(tl.extra.cuda.libdevice.rint(lo_cb * s_rel), -127.0, 127.0)
            w_odd = tl.clamp(tl.extra.cuda.libdevice.rint(hi_cb * s_rel), -127.0, 127.0)

            acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)

        s_ch = tl.load(SCH_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        out = acc * s_ch * xs
        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, out.to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_w6a8_gemv_kernel(
        X_ptr, XS_ptr, Q_ptr, SREL_ptr, SCH_ptr, E4M3_LUT_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_q_row, stride_srel_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        xs = tl.load(XS_ptr + tok).to(tl.float32)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        half_bk: tl.constexpr = BLOCK_K // 2
        offs_b = tl.arange(0, half_bk)  # 0..31 -> covers 64 cols (2j, 2j+1)
        hi_plane_base = K // 2

        for k0 in range(0, K, BLOCK_K):
            x_even = tl.load(X_ptr + tok * stride_x_m + k0 + offs_b * 2).to(tl.float32)
            x_odd = tl.load(X_ptr + tok * stride_x_m + k0 + offs_b * 2 + 1).to(tl.float32)

            # Low 4-bit nibble plane: [N, K/2]
            lo_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + (k0 // 2) + offs_b[None, :]
            lo_byte = tl.load(lo_ptrs, mask=mask_n[:, None], other=0).to(tl.uint8).to(tl.int32)
            lo_even = lo_byte & 15
            lo_odd = (lo_byte >> 4) & 15

            # High 2-bit plane: [N, K/4], 4 codes per byte -> col c lives at byte c//4, shift 2*(c%4)
            col_even = k0 + offs_b * 2
            hi_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + hi_plane_base + (col_even[None, :] // 4)
            hi_byte = tl.load(hi_ptrs, mask=mask_n[:, None], other=0).to(tl.uint8).to(tl.int32)
            shift_even = 2 * (col_even % 4)
            shift_odd = shift_even + 2
            hi_even = (hi_byte >> shift_even[None, :]) & 3
            hi_odd = (hi_byte >> shift_odd[None, :]) & 3

            code_even = (((hi_even << 4) | lo_even) - 32).to(tl.float32)
            code_odd = (((hi_odd << 4) | lo_odd) - 32).to(tl.float32)

            g_offs = (k0 // 16) + (offs_b // 8)
            s_ptrs = SREL_ptr + row_ids[:, None] * stride_srel_row + g_offs[None, :]
            s_u8 = tl.load(s_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
            s_rel = tl.load(E4M3_LUT_ptr + s_u8)

            w_even = tl.clamp(tl.extra.cuda.libdevice.rint(code_even * s_rel), -127.0, 127.0)
            w_odd = tl.clamp(tl.extra.cuda.libdevice.rint(code_odd * s_rel), -127.0, 127.0)

            acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)

        s_ch = tl.load(SCH_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        out = acc * s_ch * xs
        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, out.to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_int8_gemv_kernel(
        X_ptr, XS_ptr, W_ptr, SW_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_w_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        xs = tl.load(XS_ptr + tok).to(tl.float32)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)

        for k0 in range(0, K, BLOCK_K):
            xv = tl.load(X_ptr + tok * stride_x_m + k0 + offs_k).to(tl.float32)
            w_ptrs = W_ptr + row_ids[:, None] * stride_w_row + k0 + offs_k[None, :]
            wv = tl.load(w_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)

        sw = tl.load(SW_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        out = acc * sw * xs
        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, out.to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_fp_gemv_kernel(
        X_ptr, W_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_w_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)

        for k0 in range(0, K, BLOCK_K):
            xv = tl.load(X_ptr + tok * stride_x_m + k0 + offs_k).to(tl.float32)
            w_ptrs = W_ptr + row_ids[:, None] * stride_w_row + k0 + offs_k[None, :]
            wv = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)

        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, acc.to(Out_ptr.dtype.element_ty), mask=mask_n)


def _launch_moe_bank_gemv(
    x_in: torch.Tensor,
    flat_idx: torch.Tensor,
    bank,
    top_k: int,
    per_token_x: bool,
) -> torch.Tensor:
    mode = _bank_mode(bank)
    mk = flat_idx.numel()
    n = bank.out_features
    k = bank.in_features
    out = torch.empty((mk, n), dtype=x_in.dtype, device=x_in.device)

    block_n = 32 if n >= 512 else 16
    block_k = 64
    grid = (mk, triton.cdiv(n, block_n))

    w = bank.weight
    if mode in ("w4a8", "w6a8"):
        params = w._params
        xq, xs = _quantize_input_once(x_in, convrot=True, convrot_groupsize=params.convrot_groupsize)
        qdata = w._qdata.contiguous()
        s_rel_u8 = params.scale.contiguous().view(torch.uint8)
        s_ch = params.s_channel.contiguous()
        e4m3_lut = _e4m3_fp32_lut(x_in.device)
        if mode == "w4a8":
            cb = params.codebook if params.codebook is not None else default_w4a8_codebook(16, device=x_in.device)
            cb = cb.to(device=x_in.device, dtype=torch.float32).contiguous()
            _launch_triton(
                _moe_w4a8_gemv_kernel, grid,
                xq, xs, qdata, s_rel_u8, s_ch, cb, e4m3_lut, flat_idx, out,
                xq.stride(0), qdata.stride(0), s_rel_u8.stride(0), out.stride(0),
                top_k, n, k,
                PER_TOKEN_X=per_token_x,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
        else:
            _launch_triton(
                _moe_w6a8_gemv_kernel, grid,
                xq, xs, qdata, s_rel_u8, s_ch, e4m3_lut, flat_idx, out,
                xq.stride(0), qdata.stride(0), s_rel_u8.stride(0), out.stride(0),
                top_k, n, k,
                PER_TOKEN_X=per_token_x,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
    elif mode in ("int8_convrot", "int8_plain"):
        params = w._params
        xq, xs = _quantize_input_once(
            x_in,
            convrot=(mode == "int8_convrot"),
            convrot_groupsize=int(getattr(params, "convrot_groupsize", 256)),
        )
        qdata = w._qdata.contiguous()
        sw = params.scale.reshape(-1).contiguous()
        _launch_triton(
            _moe_int8_gemv_kernel, grid,
            xq, xs, qdata, sw, flat_idx, out,
            xq.stride(0), qdata.stride(0), out.stride(0),
            top_k, n, k,
            PER_TOKEN_X=per_token_x,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
    else:
        w2d = w.reshape(bank.num_experts * n, k).contiguous()
        xc = x_in.contiguous()
        _launch_triton(
            _moe_fp_gemv_kernel, grid,
            xc, w2d, flat_idx, out,
            xc.stride(0), w2d.stride(0), out.stride(0),
            top_k, n, k,
            PER_TOKEN_X=per_token_x,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return out


def triton_moe_decode(
    x_2d: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_bank,
    down_bank,
    moe_intermediate_size: int,
) -> torch.Tensor:
    """Zero-sync, CUDA-graphable grouped MoE decode for M <= 8 tokens."""
    num_tokens, hidden = x_2d.shape
    top_k = topk_idx.shape[1]
    flat_idx = topk_idx.reshape(-1).contiguous()

    # 1) gate_up_proj for all (num_tokens * top_k) active experts in ONE launch (input shared across top_k).
    gu = _launch_moe_bank_gemv(x_2d, flat_idx, gate_up_bank, top_k=top_k, per_token_x=False)
    gate, up = gu.chunk(2, dim=-1)
    act = F.silu(gate) * up

    pad = down_bank.in_features - moe_intermediate_size
    if pad > 0:
        act = F.pad(act, (0, pad))

    # 2) down_proj for all (num_tokens * top_k) active experts in ONE launch.
    down_out = _launch_moe_bank_gemv(act, flat_idx, down_bank, top_k=top_k, per_token_x=True)

    # 3) Weighted top-k reduction in FP32.
    weighted = down_out.view(num_tokens, top_k, hidden).float() * topk_weight.unsqueeze(-1)
    return weighted.sum(dim=1).to(x_2d.dtype)


# ==============================================================================
# 3. Split-KV FlashDecoding (head_dim=128, BF16 / INT8 / FP8-E4M3, M=1..8 & Tree)
# ==============================================================================

def triton_split_kv_available(q: torch.Tensor) -> bool:
    return _TRITON_AVAILABLE and q.is_cuda and q.shape[-1] in (32, 64, 128, 256)


if _TRITON_AVAILABLE:

    @triton.jit
    def _split_kv_decode_stage1_kernel(
        Q_ptr, K_ptr, V_ptr, KS_ptr, VS_ptr, E4M3_LUT_ptr, KVLEN_ptr, MASK_ptr,
        POUT_ptr, PLSE_ptr,
        stride_q_b, stride_q_h, stride_q_s, stride_q_d,
        stride_k_b, stride_k_h, stride_k_t, stride_k_d,
        stride_v_b, stride_v_h, stride_v_t, stride_v_d,
        stride_ks_b, stride_ks_h, stride_ks_t,
        stride_po_b, stride_po_h, stride_po_s, stride_po_sp, stride_po_d,
        stride_pl_b, stride_pl_h, stride_pl_s, stride_pl_sp,
        H_KV, Q_LEN, NUM_SPLITS, sm_scale,
        HAS_SCALES: tl.constexpr,
        IS_FP8_E4M3: tl.constexpr,
        HAS_TREE_MASK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_sp = tl.program_id(2)

        b = pid_bh // H_KV
        h = pid_bh % H_KV

        kv_len = tl.load(KVLEN_ptr + b).to(tl.int32)
        prefix_len = kv_len - Q_LEN
        # Partition [0, kv_len) across NUM_SPLITS chunks aligned to BLOCK_N.
        total_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
        blk_start = pid_sp * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, total_blocks)

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(Q_ptr + b * stride_q_b + h * stride_q_h + pid_s * stride_q_s + offs_d * stride_q_d).to(tl.float32)

        tree_bits = tl.load(MASK_ptr + pid_s).to(tl.int32) if HAS_TREE_MASK else 0

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for blk in range(blk_start, blk_end):
            offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            valid = offs_n < kv_len
            if HAS_TREE_MASK:
                rel = offs_n - prefix_len
                in_prefix = offs_n < prefix_len
                in_step = (rel >= 0) & (rel < Q_LEN)
                bit_ok = ((tree_bits >> tl.maximum(rel, 0)) & 1) != 0
                valid = valid & (in_prefix | (in_step & bit_ok))
            else:
                # Causal staircase: query row pid_s attends slots <= prefix_len + pid_s.
                valid = valid & (offs_n <= (prefix_len + pid_s))

            k_ptrs = K_ptr + b * stride_k_b + h * stride_k_h + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
            if IS_FP8_E4M3:
                k = tl.load(E4M3_LUT_ptr + tl.load(k_ptrs, mask=valid[:, None], other=0).to(tl.int32))
            else:
                k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
            if HAS_SCALES:
                ks = tl.load(KS_ptr + b * stride_ks_b + h * stride_ks_h + offs_n * stride_ks_t, mask=valid, other=0.0).to(tl.float32)
                k = k * ks[:, None]

            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(valid, scores, float("-inf"))

            blk_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, blk_max)
            # Avoid NaN when an entire block is masked out (-inf - -inf).
            safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.where(valid, tl.exp(scores - safe_m), 0.0)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - safe_m))
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = V_ptr + b * stride_v_b + h * stride_v_h + offs_n[:, None] * stride_v_t + offs_d[None, :] * stride_v_d
            if IS_FP8_E4M3:
                v = tl.load(E4M3_LUT_ptr + tl.load(v_ptrs, mask=valid[:, None], other=0).to(tl.int32))
            else:
                v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
            if HAS_SCALES:
                vs = tl.load(VS_ptr + b * stride_ks_b + h * stride_ks_h + offs_n * stride_ks_t, mask=valid, other=0.0).to(tl.float32)
                v = v * vs[:, None]

            acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
            m_i = m_new

        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l

        po_ptrs = (
            POUT_ptr
            + b * stride_po_b
            + h * stride_po_h
            + pid_s * stride_po_s
            + pid_sp * stride_po_sp
            + offs_d * stride_po_d
        )
        tl.store(po_ptrs, acc)
        tl.store(PLSE_ptr + b * stride_pl_b + h * stride_pl_h + pid_s * stride_pl_s + pid_sp * stride_pl_sp, lse)

    @triton.jit
    def _split_kv_decode_stage2_kernel(
        POUT_ptr, PLSE_ptr, Out_ptr,
        stride_po_b, stride_po_h, stride_po_s, stride_po_sp, stride_po_d,
        stride_pl_b, stride_pl_h, stride_pl_s, stride_pl_sp,
        stride_o_b, stride_o_s, stride_o_h, stride_o_d,
        H_KV, NUM_SPLITS: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H_KV
        h = pid_bh % H_KV

        offs_sp = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)
        lse = tl.load(PLSE_ptr + b * stride_pl_b + h * stride_pl_h + pid_s * stride_pl_s + offs_sp * stride_pl_sp)
        m = tl.max(lse, axis=0)
        safe_m = tl.where(m == float("-inf"), 0.0, m)
        w = tl.where(lse == float("-inf"), 0.0, tl.exp(lse - safe_m))
        denom = tl.sum(w, axis=0)
        w = tl.where(denom > 0.0, w / denom, 0.0)

        po = tl.load(
            POUT_ptr
            + b * stride_po_b
            + h * stride_po_h
            + pid_s * stride_po_s
            + offs_sp[:, None] * stride_po_sp
            + offs_d[None, :] * stride_po_d
        )
        out = tl.sum(po * w[:, None], axis=0)
        o_ptrs = Out_ptr + b * stride_o_b + pid_s * stride_o_s + h * stride_o_h + offs_d * stride_o_d
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty))


def triton_split_kv_flash_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_lengths: torch.Tensor,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    tree_mask: Optional[torch.Tensor] = None,
    num_splits: int = 8,
) -> torch.Tensor:
    """Split-KV FlashDecoding for q [B, H, S, D], k/v [B, H, cap, D] -> [B, S, H * D]."""
    b, h, q_len, head_dim = q.shape
    num_splits = int(2 ** math.ceil(math.log2(max(1, min(num_splits, 32)))))

    qc = q.contiguous()
    pout = torch.empty((b, h, q_len, num_splits, head_dim), dtype=torch.float32, device=q.device)
    plse = torch.empty((b, h, q_len, num_splits), dtype=torch.float32, device=q.device)
    out = torch.empty((b, q_len, h, head_dim), dtype=q.dtype, device=q.device)

    has_scales = k_scale is not None and v_scale is not None
    is_fp8 = hasattr(torch, "float8_e4m3fn") and k_cache.dtype == torch.float8_e4m3fn
    kc = k_cache.view(torch.uint8) if is_fp8 else k_cache
    vc = v_cache.view(torch.uint8) if is_fp8 else v_cache
    e4m3_lut = _e4m3_fp32_lut(q.device) if is_fp8 else q
    ks = k_scale if has_scales else q
    vs = v_scale if has_scales else q
    has_mask = tree_mask is not None
    tm = tree_mask if has_mask else kv_lengths

    _launch_triton(
        _split_kv_decode_stage1_kernel, (b * h, q_len, num_splits),
        qc, kc, vc, ks, vs, e4m3_lut, kv_lengths, tm,
        pout, plse,
        qc.stride(0), qc.stride(1), qc.stride(2), qc.stride(3),
        kc.stride(0), kc.stride(1), kc.stride(2), kc.stride(3),
        vc.stride(0), vc.stride(1), vc.stride(2), vc.stride(3),
        ks.stride(0) if has_scales else 0,
        ks.stride(1) if has_scales else 0,
        ks.stride(2) if has_scales else 0,
        pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3), pout.stride(4),
        plse.stride(0), plse.stride(1), plse.stride(2), plse.stride(3),
        h, q_len, num_splits, head_dim ** -0.5,
        HAS_SCALES=has_scales,
        IS_FP8_E4M3=is_fp8,
        HAS_TREE_MASK=has_mask,
        BLOCK_N=64,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    _launch_triton(
        _split_kv_decode_stage2_kernel, (b * h, q_len),
        pout, plse, out,
        pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3), pout.stride(4),
        plse.stride(0), plse.stride(1), plse.stride(2), plse.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        h,
        NUM_SPLITS=num_splits,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return out.reshape(b, q_len, h * head_dim)
