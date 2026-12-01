"""Header-first safetensors loader, raw-checkpoint adapter, tokenizer, and VRAM lifecycle manager."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import comfy.model_management as mm
import comfy.model_patcher
import comfy.utils
import folder_paths

from .config import UnlimitedSVGConfig, detect_checkpoint_format
from .decoder import UnlimitedSVGForCausalLM, build_unlimited_svg_ops


MODEL_FOLDER_KEY = "unlimited_svg"


def register_model_folders() -> None:
    """Register `models/unlimited_svg/` in ComfyUI's folder_paths registry."""
    svg_dir = os.path.join(folder_paths.models_dir, MODEL_FOLDER_KEY)
    os.makedirs(svg_dir, exist_ok=True)
    if MODEL_FOLDER_KEY not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path(MODEL_FOLDER_KEY, svg_dir)
        # Ensure .safetensors is recognized even if extensions weren't set.
        paths, exts = folder_paths.folder_names_and_paths[MODEL_FOLDER_KEY]
        exts.update({".safetensors"})


def list_unlimited_svg_models() -> list[str]:
    register_model_folders()
    found = list(folder_paths.get_filename_list(MODEL_FOLDER_KEY))
    # Also surface checkpoints placed in models/text_encoders/ with "svg" in the filename.
    try:
        for name in folder_paths.get_filename_list("text_encoders"):
            if "svg" in name.lower() and name not in found:
                found.append(f"text_encoders/{name}")
    except Exception:
        pass
    return sorted(found)


def resolve_model_path(model_name: str) -> str:
    """Validate and resolve a combo-selected checkpoint name strictly via folder_paths."""
    register_model_folders()
    if model_name.startswith("text_encoders/"):
        rel = model_name[len("text_encoders/") :]
        return folder_paths.get_full_path_or_raise("text_encoders", rel)
    return folder_paths.get_full_path_or_raise(MODEL_FOLDER_KEY, model_name)


class UnlimitedSVGTokenizer:
    """Thin wrapper over Rust `tokenizers.Tokenizer` matching the minimal HF encode/decode API."""

    def __init__(self, tokenizer_json_str: str, bos_token_id: int = 0, eos_token_id: int = 1):
        self._tok = Tokenizer.from_str(tokenizer_json_str)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self._close_angle_ids: Optional[frozenset[int]] = None

    @property
    def close_angle_ids(self) -> frozenset[int]:
        """Set of all token IDs whose vocabulary string contains `>` (for fast `</svg>` stop checks)."""
        if self._close_angle_ids is None:
            vocab = self._tok.get_vocab()
            self._close_angle_ids = frozenset(tid for piece, tid in vocab.items() if ">" in piece)
        return self._close_angle_ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def convert_raw_state_dict_to_native(
    state_dict: dict[str, torch.Tensor],
    config: UnlimitedSVGConfig,
) -> dict[str, torch.Tensor]:
    """Adapt an unconverted baidu/Unlimited-SVG BF16 state dict to native fused QKV / packed MoE banks."""
    out = dict(state_dict)

    # Drop dead CLIP patch_embedding (DeepEncoder always passes SAM's 32x32 feature map directly).
    out.pop("model.vision_model.embeddings.patch_embedding.weight", None)

    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"

        # Fuse Q, K, V -> qkv_proj
        qk, kk, vk = (
            f"{prefix}.self_attn.q_proj.weight",
            f"{prefix}.self_attn.k_proj.weight",
            f"{prefix}.self_attn.v_proj.weight",
        )
        if qk in out and kk in out and vk in out:
            out[f"{prefix}.self_attn.qkv_proj.weight"] = torch.cat((out.pop(qk), out.pop(kk), out.pop(vk)), dim=0).contiguous()

        if not config.is_moe_layer(layer_idx):
            gk, uk = f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight"
            if gk in out and uk in out:
                out[f"{prefix}.mlp.gate_up_proj.weight"] = torch.cat((out.pop(gk), out.pop(uk)), dim=0).contiguous()
        else:
            sgk = f"{prefix}.mlp.shared_experts.gate_proj.weight"
            suk = f"{prefix}.mlp.shared_experts.up_proj.weight"
            if sgk in out and suk in out:
                out[f"{prefix}.mlp.shared_experts.gate_up_proj.weight"] = torch.cat(
                    (out.pop(sgk), out.pop(suk)), dim=0
                ).contiguous()

            # Stack 64 routed experts into fused [E, 2*I, H] and [E, H, I] banks.
            e0_g = f"{prefix}.mlp.experts.0.gate_proj.weight"
            if e0_g in out:
                gu_list = []
                dn_list = []
                for e in range(config.n_routed_experts):
                    g = out.pop(f"{prefix}.mlp.experts.{e}.gate_proj.weight")
                    u = out.pop(f"{prefix}.mlp.experts.{e}.up_proj.weight")
                    d = out.pop(f"{prefix}.mlp.experts.{e}.down_proj.weight")
                    gu_list.append(torch.cat((g, u), dim=0))
                    dn_list.append(d)
                out[f"{prefix}.mlp.experts.gate_up_proj.weight"] = torch.stack(gu_list, dim=0).contiguous()
                out[f"{prefix}.mlp.experts.down_proj.weight"] = torch.stack(dn_list, dim=0).contiguous()

    return out


def _infer_moe_down_in_features(state_dict: dict[str, torch.Tensor], config: UnlimitedSVGConfig) -> int:
    """Detect whether routed MoE down_proj is padded (1024) or raw (896) even for 4/6-bit packed weights."""
    for layer_idx in range(config.num_hidden_layers):
        if not config.is_moe_layer(layer_idx):
            continue
        base = f"model.layers.{layer_idx}.mlp.experts.down_proj"
        cq = state_dict.get(f"{base}.comfy_quant")
        s_rel = state_dict.get(f"{base}.weight_s_rel")
        w = state_dict.get(f"{base}.weight")
        if cq is not None:
            meta = json.loads(cq.detach().cpu().numpy().tobytes())
            fmt = meta.get("format", "")
            gs = int(meta.get("group_size", 16))
            if s_rel is not None and fmt in {"asym_w4a8_int8", "w3a8_int8", "w5a8_int8", "w6a8_int8"}:
                return int(s_rel.shape[-1]) * gs
            if w is not None:
                return int(w.shape[-1])
        elif w is not None:
            return int(w.shape[-1])
    return config.moe_intermediate_size


def _load_tokenizer_json(state_dict: dict[str, torch.Tensor], checkpoint_path: str) -> str:
    tok_tensor = state_dict.pop("tokenizer_json", None)
    if tok_tensor is not None:
        return tok_tensor.detach().cpu().numpy().tobytes().decode("utf-8")

    # Fallback: look for sibling tokenizer.json alongside raw unconverted checkpoints.
    sibling = Path(checkpoint_path).parent / "tokenizer.json"
    if sibling.is_file():
        return sibling.read_text(encoding="utf-8")

    raise ValueError(
        "Checkpoint does not embed `tokenizer_json` and no sibling `tokenizer.json` was found next to "
        f"{Path(checkpoint_path).name}. Convert with scripts/quantize_unlimited_svg.py or place tokenizer.json beside the model."
    )


class UnlimitedSVGHandle:
    """Execution handle managing two-phase VRAM residency (vision offload -> decoder resident)."""

    def __init__(
        self,
        model: UnlimitedSVGForCausalLM,
        tokenizer: UnlimitedSVGTokenizer,
        config: UnlimitedSVGConfig,
        patcher: comfy.model_patcher.CoreModelPatcher,
        compute_dtype: torch.dtype,
        kv_dtype: str = "auto",
        moe_kernel: str = "auto_fused_triton",
        device_strategy: str = "auto_vram",
        checkpoint_name: str = "",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.patcher = patcher
        self.compute_dtype = compute_dtype
        self.kv_dtype = kv_dtype
        self.moe_kernel = moe_kernel
        self.device_strategy = device_strategy
        self.checkpoint_name = checkpoint_name
        self._gemv_packed_device: Optional[torch.device] = None

    def _use_triton_moe(self) -> bool:
        return self.moe_kernel == "auto_fused_triton"

    def _should_keep_embed_on_cpu(self, device: torch.device) -> bool:
        if device.type != "cuda":
            return False
        if self.device_strategy == "lowvram_cpu_embed":
            return True
        if self.device_strategy == "full_gpu":
            return False
        # auto_vram: keep 166-331 MB embed_tokens in CPU RAM on <= 6 GB GPUs to maximize KV cache room.
        _, total_bytes = torch.cuda.mem_get_info(device)
        return total_bytes <= 6 * (1024 ** 3)

    def _vision_modules(self):
        m = self.model.model
        return (m.sam_model, m.vision_model, m.projector)

    def _decoder_modules(self):
        m = self.model.model
        return (m.layers, m.norm, self.model.lm_head)

    def prepare_vision(self, device: torch.device) -> None:
        """Move only DeepEncoder (SAM + CLIP + projector) to `device` and free unrelated VRAM."""
        if device.type == "cuda":
            # Offload decoder first if VRAM is tight so vision peak fits comfortably.
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            if total_bytes <= 8 * (1024 ** 3) or free_bytes < 1.2 * (1024 ** 3):
                self.offload_decoder()
                mm.soft_empty_cache()

        for mod in self._vision_modules():
            mod.to(device)
        self.model.model.image_newline.data = self.model.model.image_newline.data.to(device)
        self.model.model.view_seperator.data = self.model.model.view_seperator.data.to(device)

    def offload_vision(self) -> None:
        """Immediately return the 401M DeepEncoder tower to CPU to free VRAM for decoding."""
        if self.device_strategy == "keep_vision_loaded":
            return
        cpu = torch.device("cpu")
        for mod in self._vision_modules():
            mod.to(cpu)
        self.model.model.image_newline.data = self.model.model.image_newline.data.to(cpu)
        self.model.model.view_seperator.data = self.model.model.view_seperator.data.to(cpu)
        mm.soft_empty_cache()

    def prepare_decoder(self, device: torch.device) -> bool:
        """Ensure the decoder is resident on `device` and pack eligible weights for GEMV.

        Returns `cpu_embed` (True if `embed_tokens` stays pinned on CPU).
        """
        self.offload_vision()
        cpu_embed = self._should_keep_embed_on_cpu(device)
        if cpu_embed:
            self.model.model.embed_tokens.to(torch.device("cpu"))
        else:
            self.model.model.embed_tokens.to(device)

        for mod in self._decoder_modules():
            mod.to(device)

        if device.type == "cuda" and self._gemv_packed_device != device:
            # Always MMA-pack lm_head (2.1-3.2x speedup); keep MoE banks canonical when Triton MoE is enabled.
            self.model.optimize_resident_weights_for_gemv(pack_moe=not self._use_triton_moe())
            self._gemv_packed_device = device

        return cpu_embed

    def offload_decoder(self) -> None:
        cpu = torch.device("cpu")
        self.model.model.embed_tokens.to(cpu)
        for mod in self._decoder_modules():
            mod.to(cpu)
        self._gemv_packed_device = None
        mm.soft_empty_cache()


def load_unlimited_svg_model(
    checkpoint_path: str,
    compute_dtype: Optional[torch.dtype] = None,
    kv_dtype: str = "auto",
    moe_kernel: str = "auto_fused_triton",
    device_strategy: str = "auto_vram",
) -> UnlimitedSVGHandle:
    """Header-first validate and load a native quantized or raw BF16 Unlimited-SVG checkpoint."""
    # 1) Fast safetensors header-only inspection before reading tensor payloads.
    with safe_open(checkpoint_path, framework="pt", device="cpu") as sf:
        header_keys = set(sf.keys())
        shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in header_keys if k in {
            "model.embed_tokens.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
        }}
    fmt_info = detect_checkpoint_format(header_keys, shapes=shapes)

    # 2) Load tensors onto CPU and normalize metadata.
    state_dict, metadata = comfy.utils.load_torch_file(checkpoint_path, safe_load=True, return_metadata=True)
    state_dict, _ = comfy.utils.convert_old_quants(state_dict, model_prefix="", metadata=metadata)

    # 3) Load config (embedded config_json > sibling HF config.json > defaults updated from header).
    cfg_tensor = state_dict.pop("config_json", None)
    if cfg_tensor is not None:
        config = UnlimitedSVGConfig.from_json_bytes(cfg_tensor.detach().cpu().numpy().tobytes())
    elif (Path(checkpoint_path).parent / "config.json").is_file():
        raw = json.loads((Path(checkpoint_path).parent / "config.json").read_text(encoding="utf-8"))
        lang = raw.get("language_config", raw)
        vis = raw.get("vision_config", {})
        sam_w = vis.get("width", {}).get("sam_vit_b", {})
        clip_w = vis.get("width", {}).get("clip-l-14-224", {})
        proj = raw.get("projector_config", {})
        sam_out_chans = int(state_dict["model.sam_model.neck.0.weight"].shape[0]) if "model.sam_model.neck.0.weight" in state_dict else 256
        global_idxs = tuple(int(x) for x in sam_w.get("global_attn_indexes", [2, 5, 8, 11]))
        sam_win = 14
        for bi in range(int(sam_w.get("layers", 12))):
            if bi not in global_idxs and f"model.sam_model.blocks.{bi}.attn.rel_pos_h" in state_dict:
                sam_win = (int(state_dict[f"model.sam_model.blocks.{bi}.attn.rel_pos_h"].shape[0]) + 1) // 2
                break
        config = UnlimitedSVGConfig(
            vocab_size=int(lang.get("vocab_size", 129280)),
            hidden_size=int(lang.get("hidden_size", 1280)),
            intermediate_size=int(lang.get("intermediate_size", 6848)),
            moe_intermediate_size=int(lang.get("moe_intermediate_size", 896)),
            moe_down_in_features=int(lang.get("moe_intermediate_size", 896)),
            num_hidden_layers=int(lang.get("num_hidden_layers", 12)),
            num_attention_heads=int(lang.get("num_attention_heads", 10)),
            num_key_value_heads=int(lang.get("num_key_value_heads", 10)),
            first_k_dense_replace=int(lang.get("first_k_dense_replace", 1)),
            moe_layer_freq=int(lang.get("moe_layer_freq", 1)),
            n_routed_experts=int(lang.get("n_routed_experts", 64)),
            n_shared_experts=int(lang.get("n_shared_experts", 2)),
            num_experts_per_tok=int(lang.get("num_experts_per_tok", 6)),
            routed_scaling_factor=float(lang.get("routed_scaling_factor", 1.0)),
            norm_topk_prob=bool(lang.get("norm_topk_prob", False)),
            scoring_func=str(lang.get("scoring_func", "softmax")),
            rms_norm_eps=float(lang.get("rms_norm_eps", 1e-6)),
            rope_theta=float(lang.get("rope_theta", 10000.0)),
            max_position_embeddings=int(lang.get("max_position_embeddings", 32768)),
            bos_token_id=int(lang.get("bos_token_id", 0)),
            eos_token_id=int(lang.get("eos_token_id", 1)),
            pad_token_id=int(lang.get("pad_token_id", 2)),
            sam_img_size=int(vis.get("image_size", 1024)),
            sam_embed_dim=int(sam_w.get("width", 768)),
            sam_depth=int(sam_w.get("layers", 12)),
            sam_num_heads=int(sam_w.get("heads", 12)),
            sam_out_chans=sam_out_chans,
            sam_window_size=sam_win,
            sam_global_attn_indexes=global_idxs,
            sam_downsample_channels=tuple(int(x) for x in sam_w.get("downsample_channels", [512, 1024])),
            clip_hidden_size=int(clip_w.get("width", 1024)),
            clip_num_layers=int(clip_w.get("layers", 24)),
            clip_num_heads=int(clip_w.get("heads", 16)),
            clip_ffn_hidden_size=int(clip_w.get("width", 1024)) * 4,
            clip_image_size=int(clip_w.get("image_size", 224)),
            clip_patch_size=int(clip_w.get("patch_size", 14)),
            projector_input_dim=int(proj.get("input_dim", 2048)),
        )
    else:
        config = UnlimitedSVGConfig()
        if "num_hidden_layers" in fmt_info:
            config.num_hidden_layers = int(fmt_info["num_hidden_layers"])
        if "vocab_size" in fmt_info:
            config.vocab_size = int(fmt_info["vocab_size"])
        if "hidden_size" in fmt_info:
            config.hidden_size = int(fmt_info["hidden_size"])
        if "intermediate_size" in fmt_info:
            config.intermediate_size = int(fmt_info["intermediate_size"])

    # 4) Load embedded or sibling tokenizer.json.
    tokenizer_str = _load_tokenizer_json(state_dict, checkpoint_path)
    tokenizer = UnlimitedSVGTokenizer(
        tokenizer_str,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
    )

    # 5) Auto-adapt raw unconverted BF16 checkpoint into native fused-QKV + packed-MoE layout.
    if not fmt_info["is_native"]:
        state_dict = convert_raw_state_dict_to_native(state_dict, config)

    config.moe_down_in_features = _infer_moe_down_in_features(state_dict, config)

    # 6) Resolve compute dtype & ComfyUI mixed_precision_ops.
    load_device = mm.get_torch_device()
    if compute_dtype is None:
        compute_dtype = torch.bfloat16 if mm.should_use_bf16(load_device) else torch.float16

    quant_meta = comfy.utils.detect_layer_quantization(state_dict, "")
    compute_mode = "full_precision_mm" if moe_kernel == "eager_dequant" else "fast_quantized"
    ops = build_unlimited_svg_ops(quant_meta, compute_dtype, compute_mode=compute_mode)

    model = UnlimitedSVGForCausalLM(config, device=torch.device("cpu"), dtype=compute_dtype, operations=ops)
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    # Ignore benign non-parameter metadata keys if any remain.
    real_missing = [k for k in missing if not k.endswith(".comfy_quant")]
    if real_missing:
        raise RuntimeError(
            f"Unlimited-SVG checkpoint is missing {len(real_missing)} required weights "
            f"(first 5: {real_missing[:5]})"
        )
    model.eval()

    patcher = comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=load_device,
        offload_device=torch.device("cpu"),
    )
    return UnlimitedSVGHandle(
        model=model,
        tokenizer=tokenizer,
        config=config,
        patcher=patcher,
        compute_dtype=compute_dtype,
        kv_dtype=kv_dtype,
        moe_kernel=moe_kernel,
        device_strategy=device_strategy,
        checkpoint_name=Path(checkpoint_path).name,
    )
