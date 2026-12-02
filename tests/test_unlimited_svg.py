"""Synthetic CPU & CUDA contract and parity tests for ComfyUI-Unlimited-SVG (no model downloads)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unlimited_svg.config import UnlimitedSVGConfig, detect_checkpoint_format
from unlimited_svg.decoder import UnlimitedSVGForCausalLM, build_unlimited_svg_ops
from unlimited_svg.deepencoder import _compute_rel_hw, _tiled_rel_pos_sdpa
from unlimited_svg.engine import run_unlimited_svg_candidates, run_unlimited_svg_generation
from unlimited_svg.kernels_triton import (
    sam_decomposed_rel_pos_attention,
    triton_moe_decode,
    triton_moe_supported,
    triton_sam_attn_available,
    triton_split_kv_available,
    triton_split_kv_flash_decode,
)
from unlimited_svg.loader import estimate_decode_memory, estimate_vision_memory, load_unlimited_svg_model
from unlimited_svg.kv_cache import kv_bytes_per_token
import comfy.model_management as mm
from unlimited_svg.speculative import LoopWatchdog, SVGDrafter, verify_draft_greedy
from unlimited_svg.svg_utils import (
    PadBox,
    audit_svg_structure,
    collapse_repeated_elements,
    compare_raster_images,
    composite_region_svgs,
    count_svg_elements,
    extract_and_repair_svg,
    prepare_image_for_deepencoder,
    score_svg_against_image,
    svg_rasterizer_available,
    unpad_and_clean_svg,
)

# Import quantizer script directly.
_Q_SPEC = importlib.util.spec_from_file_location(
    "quantize_unlimited_svg",
    str(REPO_ROOT / "scripts/quantize_unlimited_svg.py"),
)
_Q_MOD = importlib.util.module_from_spec(_Q_SPEC)
_Q_SPEC.loader.exec_module(_Q_MOD)


def _make_tiny_tokenizer_json(vocab_size: int = 256) -> str:
    vocab = {
        "<｜begin▁of▁sentence｜>": 0,
        "<｜end▁of▁sentence｜>": 1,
        "<｜▁pad▁｜>": 2,
        "<image>": 3,
        "SVG:": 4,
        "<svg": 5,
        ' viewBox="0 0 100 100">': 6,
        "<path": 7,
        ' d="M0 0 L10 10"': 8,
        ' fill="#ff0000"/>': 9,
        "</svg>": 10,
    }
    for i in range(len(vocab), vocab_size):
        vocab[f"tok_{i}"] = i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<｜▁pad▁｜>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok.to_str()


def _make_tiny_raw_checkpoint(src_dir: Path, dtype: torch.dtype = torch.bfloat16) -> UnlimitedSVGConfig:
    """Create a tiny raw baidu/Unlimited-SVG-formatted checkpoint (with K=128 MoE down_proj to test 128->256 pad!)."""
    torch.manual_seed(42)
    cfg = UnlimitedSVGConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=320,   # 320 % 64 == 0, 320 % 256 == 64 (mirrors 6848 alignment!)
        moe_intermediate_size=128,  # 128 % 256 != 0 (mirrors 896 alignment!)
        moe_down_in_features=128,
        num_hidden_layers=2,     # layer 0 dense, layer 1 MoE
        num_attention_heads=4,
        num_key_value_heads=4,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        n_routed_experts=4,
        n_shared_experts=2,      # shared intermediate = 256 (exact multiple of 256!)
        num_experts_per_tok=2,
        max_position_embeddings=512,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        image_token_id=3,
        sam_img_size=64,
        sam_patch_size=16,
        sam_embed_dim=256,
        sam_depth=2,
        sam_num_heads=4,
        sam_mlp_ratio=4,
        sam_out_chans=64,
        sam_window_size=2,
        sam_global_attn_indexes=(1,),
        sam_downsample_channels=(128, 256),
        clip_hidden_size=256,
        clip_num_layers=2,
        clip_num_heads=4,
        clip_ffn_hidden_size=1024,
        clip_image_size=28,
        clip_patch_size=14,
        projector_input_dim=512,
    )

    sd: dict[str, torch.Tensor] = {}

    def rnd(*shape):
        return (torch.randn(*shape, dtype=torch.float32) * 0.05).to(dtype)

    # SAM ViT-B
    grid = cfg.sam_img_size // cfg.sam_patch_size  # 4
    sd["model.sam_model.patch_embed.proj.weight"] = rnd(cfg.sam_embed_dim, 3, cfg.sam_patch_size, cfg.sam_patch_size)
    sd["model.sam_model.patch_embed.proj.bias"] = rnd(cfg.sam_embed_dim)
    sd["model.sam_model.pos_embed"] = rnd(1, grid, grid, cfg.sam_embed_dim)
    for i in range(cfg.sam_depth):
        bp = f"model.sam_model.blocks.{i}"
        in_sz = grid if i in cfg.sam_global_attn_indexes else cfg.sam_window_size
        sd[f"{bp}.norm1.weight"] = torch.ones(cfg.sam_embed_dim, dtype=dtype)
        sd[f"{bp}.norm1.bias"] = torch.zeros(cfg.sam_embed_dim, dtype=dtype)
        sd[f"{bp}.attn.qkv.weight"] = rnd(cfg.sam_embed_dim * 3, cfg.sam_embed_dim)
        sd[f"{bp}.attn.qkv.bias"] = rnd(cfg.sam_embed_dim * 3)
        sd[f"{bp}.attn.proj.weight"] = rnd(cfg.sam_embed_dim, cfg.sam_embed_dim)
        sd[f"{bp}.attn.proj.bias"] = rnd(cfg.sam_embed_dim)
        sd[f"{bp}.attn.rel_pos_h"] = rnd(2 * in_sz - 1, cfg.sam_embed_dim // cfg.sam_num_heads)
        sd[f"{bp}.attn.rel_pos_w"] = rnd(2 * in_sz - 1, cfg.sam_embed_dim // cfg.sam_num_heads)
        sd[f"{bp}.norm2.weight"] = torch.ones(cfg.sam_embed_dim, dtype=dtype)
        sd[f"{bp}.norm2.bias"] = torch.zeros(cfg.sam_embed_dim, dtype=dtype)
        sd[f"{bp}.mlp.lin1.weight"] = rnd(cfg.sam_embed_dim * cfg.sam_mlp_ratio, cfg.sam_embed_dim)
        sd[f"{bp}.mlp.lin1.bias"] = rnd(cfg.sam_embed_dim * cfg.sam_mlp_ratio)
        sd[f"{bp}.mlp.lin2.weight"] = rnd(cfg.sam_embed_dim, cfg.sam_embed_dim * cfg.sam_mlp_ratio)
        sd[f"{bp}.mlp.lin2.bias"] = rnd(cfg.sam_embed_dim)

    sd["model.sam_model.neck.0.weight"] = rnd(cfg.sam_out_chans, cfg.sam_embed_dim, 1, 1)
    sd["model.sam_model.neck.1.weight"] = torch.ones(cfg.sam_out_chans, dtype=dtype)
    sd["model.sam_model.neck.1.bias"] = torch.zeros(cfg.sam_out_chans, dtype=dtype)
    sd["model.sam_model.neck.2.weight"] = rnd(cfg.sam_out_chans, cfg.sam_out_chans, 3, 3)
    sd["model.sam_model.neck.3.weight"] = torch.ones(cfg.sam_out_chans, dtype=dtype)
    sd["model.sam_model.neck.3.bias"] = torch.zeros(cfg.sam_out_chans, dtype=dtype)
    sd["model.sam_model.net_2.weight"] = rnd(cfg.sam_downsample_channels[0], cfg.sam_out_chans, 3, 3)
    sd["model.sam_model.net_3.weight"] = rnd(cfg.sam_downsample_channels[1], cfg.sam_downsample_channels[0], 3, 3)

    # CLIP
    num_pos = (cfg.clip_image_size // cfg.clip_patch_size) ** 2 + 1
    sd["model.vision_model.embeddings.class_embedding"] = rnd(cfg.clip_hidden_size)
    sd["model.vision_model.embeddings.patch_embedding.weight"] = rnd(cfg.clip_hidden_size, 3, cfg.clip_patch_size, cfg.clip_patch_size)
    sd["model.vision_model.embeddings.position_embedding.weight"] = rnd(num_pos, cfg.clip_hidden_size)
    sd["model.vision_model.pre_layrnorm.weight"] = torch.ones(cfg.clip_hidden_size, dtype=dtype)
    sd["model.vision_model.pre_layrnorm.bias"] = torch.zeros(cfg.clip_hidden_size, dtype=dtype)
    for i in range(cfg.clip_num_layers):
        cp = f"model.vision_model.transformer.layers.{i}"
        sd[f"{cp}.layer_norm1.weight"] = torch.ones(cfg.clip_hidden_size, dtype=dtype)
        sd[f"{cp}.layer_norm1.bias"] = torch.zeros(cfg.clip_hidden_size, dtype=dtype)
        sd[f"{cp}.self_attn.qkv_proj.weight"] = rnd(cfg.clip_hidden_size * 3, cfg.clip_hidden_size)
        sd[f"{cp}.self_attn.qkv_proj.bias"] = rnd(cfg.clip_hidden_size * 3)
        sd[f"{cp}.self_attn.out_proj.weight"] = rnd(cfg.clip_hidden_size, cfg.clip_hidden_size)
        sd[f"{cp}.self_attn.out_proj.bias"] = rnd(cfg.clip_hidden_size)
        sd[f"{cp}.layer_norm2.weight"] = torch.ones(cfg.clip_hidden_size, dtype=dtype)
        sd[f"{cp}.layer_norm2.bias"] = torch.zeros(cfg.clip_hidden_size, dtype=dtype)
        sd[f"{cp}.mlp.fc1.weight"] = rnd(cfg.clip_ffn_hidden_size, cfg.clip_hidden_size)
        sd[f"{cp}.mlp.fc1.bias"] = rnd(cfg.clip_ffn_hidden_size)
        sd[f"{cp}.mlp.fc2.weight"] = rnd(cfg.clip_hidden_size, cfg.clip_ffn_hidden_size)
        sd[f"{cp}.mlp.fc2.bias"] = rnd(cfg.clip_hidden_size)

    # Projector + specials
    sd["model.projector.layers.weight"] = rnd(cfg.hidden_size, cfg.projector_input_dim)
    sd["model.projector.layers.bias"] = rnd(cfg.hidden_size)
    sd["model.image_newline"] = rnd(cfg.hidden_size)
    sd["model.view_seperator"] = rnd(cfg.hidden_size)

    # Language model
    sd["model.embed_tokens.weight"] = rnd(cfg.vocab_size, cfg.hidden_size)
    sd["model.norm.weight"] = torch.ones(cfg.hidden_size, dtype=dtype)
    sd["lm_head.weight"] = rnd(cfg.vocab_size, cfg.hidden_size)

    for layer_idx in range(cfg.num_hidden_layers):
        lp = f"model.layers.{layer_idx}"
        sd[f"{lp}.input_layernorm.weight"] = torch.ones(cfg.hidden_size, dtype=dtype)
        sd[f"{lp}.post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size, dtype=dtype)
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            sd[f"{lp}.self_attn.{p}.weight"] = rnd(cfg.hidden_size, cfg.hidden_size)
        if not cfg.is_moe_layer(layer_idx):
            sd[f"{lp}.mlp.gate_proj.weight"] = rnd(cfg.intermediate_size, cfg.hidden_size)
            sd[f"{lp}.mlp.up_proj.weight"] = rnd(cfg.intermediate_size, cfg.hidden_size)
            sd[f"{lp}.mlp.down_proj.weight"] = rnd(cfg.hidden_size, cfg.intermediate_size)
        else:
            sd[f"{lp}.mlp.gate.weight"] = rnd(cfg.n_routed_experts, cfg.hidden_size)
            sd[f"{lp}.mlp.shared_experts.gate_proj.weight"] = rnd(cfg.shared_intermediate_size, cfg.hidden_size)
            sd[f"{lp}.mlp.shared_experts.up_proj.weight"] = rnd(cfg.shared_intermediate_size, cfg.hidden_size)
            sd[f"{lp}.mlp.shared_experts.down_proj.weight"] = rnd(cfg.hidden_size, cfg.shared_intermediate_size)
            for e in range(cfg.n_routed_experts):
                sd[f"{lp}.mlp.experts.{e}.gate_proj.weight"] = rnd(cfg.moe_intermediate_size, cfg.hidden_size)
                sd[f"{lp}.mlp.experts.{e}.up_proj.weight"] = rnd(cfg.moe_intermediate_size, cfg.hidden_size)
                sd[f"{lp}.mlp.experts.{e}.down_proj.weight"] = rnd(cfg.hidden_size, cfg.moe_intermediate_size)

    src_dir.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(src_dir / "model-00001-of-000001.safetensors"))
    (src_dir / "tokenizer.json").write_text(_make_tiny_tokenizer_json(cfg.vocab_size), encoding="utf-8")
    raw_cfg = {
        "language_config": {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "first_k_dense_replace": cfg.first_k_dense_replace,
            "moe_layer_freq": cfg.moe_layer_freq,
            "n_routed_experts": cfg.n_routed_experts,
            "n_shared_experts": cfg.n_shared_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "max_position_embeddings": cfg.max_position_embeddings,
            "bos_token_id": cfg.bos_token_id,
            "eos_token_id": cfg.eos_token_id,
            "pad_token_id": cfg.pad_token_id,
        },
        "vision_config": {
            "image_size": cfg.sam_img_size,
            "width": {
                "sam_vit_b": {
                    "width": cfg.sam_embed_dim,
                    "layers": cfg.sam_depth,
                    "heads": cfg.sam_num_heads,
                    "global_attn_indexes": list(cfg.sam_global_attn_indexes),
                    "downsample_channels": list(cfg.sam_downsample_channels),
                },
                "clip-l-14-224": {
                    "width": cfg.clip_hidden_size,
                    "layers": cfg.clip_num_layers,
                    "heads": cfg.clip_num_heads,
                    "image_size": cfg.clip_image_size,
                    "patch_size": cfg.clip_patch_size,
                },
            },
        },
        "projector_config": {"input_dim": cfg.projector_input_dim, "n_embed": cfg.hidden_size},
    }
    (src_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    return cfg


class TestUnlimitedSVGCPU(unittest.TestCase):
    def test_notebook_embedded_script_is_byte_identical(self):
        script_text = (REPO_ROOT / "scripts/quantize_unlimited_svg.py").read_text(encoding="utf-8")
        nb = json.loads((REPO_ROOT / "notebooks/kaggle_quantize_unlimited_svg.ipynb").read_text(encoding="utf-8"))
        found = None
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if "QUANTIZE_SOURCE = " in src:
                ns = {}
                for line in src.splitlines():
                    if line.startswith("QUANTIZE_SOURCE = "):
                        exec(line, ns)
                        found = ns["QUANTIZE_SOURCE"]
                        break
        self.assertIsNotNone(found, "Notebook must embed QUANTIZE_SOURCE")
        self.assertEqual(found, script_text, "Notebook embedded quantize_unlimited_svg.py must be byte-identical to scripts/quantize_unlimited_svg.py")

    def test_bundled_workflows_match_schemas_and_layout(self):
        import asyncio
        import nodes as comfy_nodes
        from comfy_extras import (
            nodes_image_compare,
            nodes_images,
            nodes_mask,
            nodes_preview_any,
            nodes_primitive,
        )

        # Build live schema map from our V3 nodes + stock ComfyUI nodes
        from unlimited_svg.nodes import (
            UnlimitedSVGEncodeImage,
            UnlimitedSVGGenerate,
            UnlimitedSVGLoader,
            UnlimitedSVGPostProcess,
            UnlimitedSVGRasterize,
            UnlimitedSVGRegionTrace,
        )

        schemas = {}
        for cls in (
            UnlimitedSVGLoader,
            UnlimitedSVGEncodeImage,
            UnlimitedSVGGenerate,
            UnlimitedSVGPostProcess,
            UnlimitedSVGRasterize,
            UnlimitedSVGRegionTrace,
        ):
            s = cls.define_schema()
            schemas[s.node_id] = cls.GET_NODE_INFO_V1()

        async def _collect():
            for mod in (nodes_images, nodes_image_compare, nodes_mask, nodes_primitive):
                ext = await mod.comfy_entrypoint()
                for cls in await ext.get_node_list():
                    s = cls.define_schema()
                    schemas[s.node_id] = cls.GET_NODE_INFO_V1()

        asyncio.run(_collect())
        for nid, cls in (
            ("LoadImage", comfy_nodes.LoadImage),
            ("SaveImage", comfy_nodes.SaveImage),
            ("PreviewImage", comfy_nodes.PreviewImage),
            ("PreviewAny", nodes_preview_any.PreviewAny),
        ):
            inp = cls.INPUT_TYPES()
            schemas[nid] = {
                "input": inp,
                "input_order": {k: list(v.keys()) for k, v in inp.items() if isinstance(v, dict)},
                "output": [str(x) for x in cls.RETURN_TYPES],
                "output_name": [str(x) for x in getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES)],
            }

        widget_types = {"INT", "FLOAT", "BOOLEAN", "STRING", "COMBO", "MARKDOWN", "COLOR"}

        def expected_widget_count(info):
            order = info.get("input_order") or {}
            count = 0
            upload = False
            for sec in ("required", "optional"):
                specs = (info.get("input") or {}).get(sec) or {}
                names = order.get(sec) or list(specs.keys())
                for name in names:
                    if name not in specs:
                        continue
                    sp = specs[name]
                    t = "COMBO" if isinstance(sp[0], list) else str(sp[0])
                    opts = sp[1] if len(sp) > 1 and isinstance(sp[1], dict) else {}
                    if t in widget_types and not opts.get("forceInput"):
                        count += 1
                        if t == "INT" and (opts.get("control_after_generate") or name in ("seed", "noise_seed")):
                            count += 1
                        if any(opts.get(f) for f in ("image_upload", "video_upload", "audio_upload", "file_upload")):
                            upload = True
            if upload:
                count += 1
            return count

        wf_dir = REPO_ROOT / "workflows"
        wf_files = sorted(wf_dir.glob("*.json"))
        self.assertGreaterEqual(len(wf_files), 5, "Expected at least 5 bundled workflows")

        for wf_path in wf_files:
            raw_text = wf_path.read_text(encoding="utf-8")
            self.assertNotIn("/home/", raw_text, f"{wf_path.name} must not contain local home paths")
            wf = json.loads(raw_text)
            self.assertEqual(wf.get("version"), 0.4, f"{wf_path.name} must use LiteGraph v0.4")
            node_map = {n["id"]: n for n in wf["nodes"]}
            self.assertEqual(len(node_map), len(wf["nodes"]), f"Duplicate node IDs in {wf_path.name}")

            # 1. Validate every node type, widget count, and LoadImage placeholder
            for n in wf["nodes"]:
                ntype = n["type"]
                if ntype in ("MarkdownNote", "Reroute"):
                    continue
                self.assertIn(ntype, schemas, f"{wf_path.name}: unknown/non-core node type {ntype}")
                info = schemas[ntype]
                exp_w = expected_widget_count(info)
                self.assertEqual(
                    len(n.get("widgets_values") or []),
                    exp_w,
                    f"{wf_path.name}: node #{n['id']} ({ntype}) widgets_values len mismatch",
                )
                if ntype == "LoadImage":
                    self.assertEqual(n["widgets_values"][0], "example.png")

            # 2. Validate every link's endpoints, slots, bidirectional references, types, and direction
            for lid, oid, oslot, tid, tslot, ltype in wf["links"]:
                self.assertIn(oid, node_map, f"{wf_path.name}: link {lid} bad origin {oid}")
                self.assertIn(tid, node_map, f"{wf_path.name}: link {lid} bad target {tid}")
                src = node_map[oid]
                dst = node_map[tid]
                self.assertLess(oslot, len(src.get("outputs") or []), f"{wf_path.name}: link {lid} bad oslot")
                self.assertLess(tslot, len(dst.get("inputs") or []), f"{wf_path.name}: link {lid} bad tslot")
                out_def = src["outputs"][oslot]
                in_def = dst["inputs"][tslot]
                self.assertIn(lid, out_def.get("links") or [], f"{wf_path.name}: link {lid} missing from src outputs")
                self.assertEqual(in_def.get("link"), lid, f"{wf_path.name}: link {lid} mismatch in dst inputs")
                if out_def["type"] != "*" and in_def["type"] != "*":
                    self.assertEqual(out_def["type"], in_def["type"], f"{wf_path.name}: link {lid} type mismatch")
                    self.assertEqual(ltype, out_def["type"], f"{wf_path.name}: link {lid} declared type mismatch")
                # Left-to-right flow (no backward wires)
                self.assertLessEqual(
                    src["pos"][0] + src["size"][0],
                    dst["pos"][0],
                    f"{wf_path.name}: backward wire on link {lid} ({oid}->{tid})",
                )

            # 3. Validate zero node overlaps (including 30px header bar)
            nlist = wf["nodes"]
            for i in range(len(nlist)):
                a = nlist[i]
                th_a = 0 if a["type"] == "Reroute" else 30
                ax1, ay1 = a["pos"][0], a["pos"][1] - th_a
                ax2, ay2 = a["pos"][0] + a["size"][0], a["pos"][1] + a["size"][1]
                for j in range(i + 1, len(nlist)):
                    b = nlist[j]
                    th_b = 0 if b["type"] == "Reroute" else 30
                    bx1, by1 = b["pos"][0], b["pos"][1] - th_b
                    bx2, by2 = b["pos"][0] + b["size"][0], b["pos"][1] + b["size"][1]
                    overlaps = ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1
                    self.assertFalse(
                        overlaps,
                        f"{wf_path.name}: node #{a['id']} ({a['type']}) overlaps #{b['id']} ({b['type']})",
                    )

    def test_pure_codecs_match_comfy_kitchen(self):
        import comfy_kitchen as ck
        from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorWiseINT8Layout

        torch.manual_seed(7)
        w = torch.randn(64, 256, dtype=torch.float32)

        # INT8 ConvRot-256 parity
        pure_i8 = _Q_MOD.quantize_linear_int8(w, torch.device("cpu"), convrot=True, convrot_groupsize=256, use_pure=True)
        with ck.use_backend("eager"):
            ck_q, ck_p = TensorWiseINT8Layout.quantize(w, per_channel=True, convrot=True, convrot_groupsize=256)
        self.assertTrue(torch.equal(pure_i8["weight"], ck_q))
        self.assertTrue(torch.allclose(pure_i8["weight_scale"], ck_p.scale, atol=1e-6))

        # W4A8 parity
        pure_w4 = _Q_MOD.quantize_linear_wxa8(w, torch.device("cpu"), bits=4, use_pure=True)
        with ck.use_backend("eager"):
            w4_q, w4_p = AsymW4A8Int8Layout.quantize(w, group_size=16, convrot_groupsize=256, bits=4, codebook=True)
        w4_deq_pure = AsymW4A8Int8Layout.dequantize(
            pure_w4["weight"],
            AsymW4A8Int8Layout.Params(
                scale=pure_w4["weight_s_rel"],
                s_channel=pure_w4["weight_s_channel"],
                codebook=pure_w4["weight_codebook"],
                orig_dtype=torch.float32,
                orig_shape=(64, 256),
                group_size=16,
                convrot_groupsize=256,
            ),
        )
        w4_deq_ck = AsymW4A8Int8Layout.dequantize(w4_q, w4_p)
        rel_err = (w4_deq_pure - w4_deq_ck).norm() / w4_deq_ck.norm()
        self.assertLess(float(rel_err), 1e-4)

        # W6A8 parity
        pure_w6 = _Q_MOD.quantize_linear_wxa8(w, torch.device("cpu"), bits=6, use_pure=True)
        with ck.use_backend("eager"):
            w6_q, w6_p = AsymW4A8Int8Layout.quantize(w, group_size=16, convrot_groupsize=256, bits=6, codebook=False, scale_search=True)
        w6_deq_pure = AsymW4A8Int8Layout.dequantize(
            pure_w6["weight"],
            AsymW4A8Int8Layout.Params(
                scale=pure_w6["weight_s_rel"],
                s_channel=pure_w6["weight_s_channel"],
                codebook=None,
                orig_dtype=torch.float32,
                orig_shape=(64, 256),
                group_size=16,
                convrot_groupsize=256,
            ),
        )
        w6_deq_ck = AsymW4A8Int8Layout.dequantize(w6_q, w6_p)
        rel_err6 = (w6_deq_pure - w6_deq_ck).norm() / w6_deq_ck.norm()
        self.assertLess(float(rel_err6), 1e-4)

    def test_svg_repair_keeps_elements_after_a_mid_file_defect(self):
        head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">'
        ok = "".join(f'<path d="M{i} 0L{i} 9" fill="#000"/>' for i in range(200))
        cases = {
            "duplicate attribute": '<path d="M0 0" fill="#000" fill="#111"/>',
            "bare ampersand": '<text x="1" y="2">A & B</text>',
            "control character": '<path d="M0 0\x01" fill="#000"/>',
            "unquoted attribute": '<path d="M0 0" fill=#000/>',
        }
        for name, bad in cases.items():
            with self.subTest(name):
                repaired, was_repaired = extract_and_repair_svg(head + ok + bad + ok + "</svg>")
                self.assertTrue(was_repaired)
                root = ET.fromstring(repaired)
                self.assertGreaterEqual(sum(1 for el in root if el.tag.endswith("path")), 400)

        # A dangling paint reference is pointed at the one id sharing its prefix; an ambiguous one is left alone.
        refs = (
            head + '<defs><linearGradient id="skinGradient"/><linearGradient id="hairA"/><linearGradient id="hairB"/></defs>'
            '<path d="M0 0" fill="url(#skinGrad)"/><path d="M0 0" fill="url(#hair)"/></svg>'
        )
        fixed, was_repaired = extract_and_repair_svg(refs)
        self.assertTrue(was_repaired)
        self.assertIn('fill="url(#skinGradient)"', fixed)
        self.assertIn('fill="url(#hair)"', fixed)
        self.assertEqual(extract_and_repair_svg(refs, repair=False), (refs, False))

    def test_svg_loop_tail_is_collapsed_and_audited(self):
        loop = '<path d="M10 10 L200 200 L300 10 Z" fill="#123456"/>'
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<path d="M1 1 L2 2" fill="url(#gone)"/>' + loop * 7 + "\n" + loop + '<rect width="1" height="1"/></svg>'
        )
        audit = audit_svg_structure(svg)
        self.assertTrue(audit["xml_ok"])
        self.assertEqual(audit["missing_refs"], ["gone"])
        self.assertEqual(audit["max_element_repeat"], 8)

        collapsed, removed = collapse_repeated_elements(svg)
        self.assertEqual(removed, 7)
        self.assertEqual(collapsed.count(loop), 1)
        self.assertEqual(audit_svg_structure(collapsed)["max_element_repeat"], 1)
        # Short or non-adjacent repeats are real drawing content and stay.
        keep = '<svg><circle r="1"/><circle r="1"/>' + loop + '<g/>' + loop + "</svg>"
        self.assertEqual(collapse_repeated_elements(keep), (keep, 0))

    @unittest.skipUnless(svg_rasterizer_available(), "needs resvg-py or cairosvg")
    def test_score_prefers_the_svg_that_matches_the_image(self):
        img = torch.ones((1, 96, 128, 3))
        img[:, 24:72, 32:96] = torch.tensor([0.8, 0.1, 0.1])  # red box on white
        match = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 96"><rect x="32" y="24" width="64" height="48" fill="#cc1a1a"/></svg>'
        shifted = match.replace('x="32" y="24"', 'x="4" y="4"')
        empty = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 96"/>'
        scores = [score_svg_against_image(svg, img)["score"] for svg in (match, shifted, empty)]
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[0], scores[2])
        self.assertEqual(score_svg_against_image("<svg", img)["score"], -100.0)

    def test_svg_utils_preprocess_repair_unpad_composite(self):
        # RGBA alpha-on-white + gray-pad aspect ratio tracking
        rgba = torch.zeros((1, 200, 400, 4), dtype=torch.float32)
        rgba[..., 0] = 1.0  # red where opaque
        rgba[:, :, :200, 3] = 1.0  # left half opaque red, right half transparent -> white
        img_t, pad_box = prepare_image_for_deepencoder(rgba, target_size=128)
        self.assertEqual(tuple(img_t.shape), (1, 3, 128, 128))
        self.assertEqual(pad_box.width, 128)
        self.assertEqual(pad_box.height, 64)
        self.assertEqual(pad_box.y, 32)

        # Truncated SVG auto-repair
        truncated = 'prefix <svg viewBox="0 0 2048 2048"><rect width="2048" height="2048" fill="#7f7f7f"/><g id="a"><path d="M1.23456 2.98765 L10 10"/><path d="M5'
        repaired, was_repaired = extract_and_repair_svg(truncated, repair=True)
        self.assertTrue(was_repaired)
        ET.fromstring(repaired)  # Must parse cleanly!

        # Gray background stripping + viewBox un-pad + decimal rounding
        cleaned = unpad_and_clean_svg(
            repaired,
            pad_box=PadBox(x=0, y=512, width=2048, height=1024, orig_width=1920, orig_height=960, canvas_size=2048),
            strip_gray_bg=True,
            round_decimals=2,
        )
        root = ET.fromstring(cleaned)
        self.assertEqual(root.attrib["width"], "1920")
        self.assertEqual(root.attrib["height"], "960")
        self.assertIn("1.23", cleaned)
        self.assertNotIn("#7f7f7f", cleaned)
        counts = count_svg_elements(cleaned)
        self.assertEqual(counts["valid_xml"], 1)
        self.assertEqual(counts["paths"], 1)

        # Region compositing with ID namespacing
        r1 = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><linearGradient id="g1"/></defs><rect width="100" height="100" fill="url(#g1)"/></svg>'
        r2 = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><linearGradient id="g1"/></defs><circle cx="50" cy="50" r="40" fill="url(#g1)"/></svg>'
        master = composite_region_svgs(500, 300, [(10, 20, 100, 100, r1, "box1"), (200, 50, 150, 150, r2, "box2")])
        self.assertIn("r0_g1", master)
        self.assertIn("r1_g1", master)
        ET.fromstring(master)

        # Raster comparison helper
        a = torch.rand((1, 64, 64, 3))
        vis, metrics = compare_raster_images(a, a)
        self.assertEqual(tuple(vis.shape), (1, 64, 64, 3))
        self.assertGreater(metrics["ssim"], 0.999)
        self.assertGreater(metrics["psnr"], 90.0)

    def test_speculative_drafter_and_loop_watchdog(self):
        drafter = SVGDrafter(tokenizer=None, mode="ngram_only", max_draft=4)
        drafter.observe([10, 20, 30, 40, 50, 10, 20])
        self.assertEqual(drafter.propose(), [30, 40, 50, 10])

        # Greedy verification matches all 3 drafts + emits bonus 4th token
        logits = torch.full((1, 4, 64), -10.0)
        logits[0, 0, 30] = 5.0
        logits[0, 1, 40] = 5.0
        logits[0, 2, 50] = 5.0
        logits[0, 3, 61] = 5.0
        acc, matched = verify_draft_greedy(logits, [30, 40, 50])
        self.assertEqual(matched, 3)
        self.assertEqual(acc, [30, 40, 50, 61])

        # Mismatch on draft index 1 rejects tail and returns corrected token
        logits[0, 1, 40] = -10.0
        logits[0, 1, 42] = 5.0
        acc2, matched2 = verify_draft_greedy(logits, [30, 40, 50])
        self.assertEqual(matched2, 1)
        self.assertEqual(acc2, [30, 42])

        # Loop watchdog triggers on 6x repetition of an 8-token cycle
        wd = LoopWatchdog(enabled=True, min_period=8, max_period=32, min_repeats=6)
        cycle = [1, 2, 3, 4, 5, 6, 7, 8]
        triggered = False
        for _ in range(6):
            if wd.update(cycle):
                triggered = True
        self.assertTrue(triggered)

    def test_v3_extension_entrypoint_and_schemas(self):
        import importlib
        # Load the custom node package directly without mutating ComfyUI core.
        spec = importlib.util.spec_from_file_location("comfyui_unlimited_svg_pkg", str(REPO_ROOT / "__init__.py"), submodule_search_locations=[str(REPO_ROOT)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["comfyui_unlimited_svg_pkg"] = pkg
        spec.loader.exec_module(pkg)
        ext = asyncio.run(pkg.comfy_entrypoint())
        nodes = asyncio.run(ext.get_node_list())
        self.assertEqual(len(nodes), 6)
        for cls in nodes:
            schema = cls.define_schema()
            self.assertTrue(schema.node_id.startswith("UnlimitedSVG"))


    def test_memory_estimates_cover_kv_cache_and_scale(self):
        cfg = UnlimitedSVGConfig()
        # 12 layers x (K+V) x 10 heads x 128: bf16 = 61,440 B/token; int8 + fp16 scale = 31,200 B/token.
        self.assertEqual(kv_bytes_per_token(cfg, "bf16", torch.bfloat16), 61440)
        self.assertEqual(kv_bytes_per_token(cfg, "int8", torch.bfloat16), 31200)
        for kv in ("bf16", "int8"):
            small = estimate_decode_memory(cfg, 2048, kv, torch.bfloat16)
            large = estimate_decode_memory(cfg, 30000, kv, torch.bfloat16)
            self.assertLess(small, large)
            # The 32K tier must be reserved x1.5 (old + new cache coexist while growing).
            self.assertGreaterEqual(large, int(1.5 * 32768 * kv_bytes_per_token(cfg, kv, torch.bfloat16)))
        self.assertLess(estimate_vision_memory(1024), estimate_vision_memory(2048))

    def test_no_manual_residency_in_package(self):
        # Residency belongs to ComfyUI's model management: no hand-rolled .to(device) moves,
        # cache flushes or raw driver free-memory probes in the runtime package.
        import re
        pattern = re.compile(r"mem_get_info|soft_empty_cache|empty_cache\(|\.to\(cpu\)|offload_(vision|decoder)|prepare_(vision|decoder)")
        for path in sorted((REPO_ROOT / "unlimited_svg").glob("*.py")):
            hits = [ln for ln in path.read_text(encoding="utf-8").splitlines() if pattern.search(ln)]
            self.assertEqual(hits, [], f"{path.name} manages VRAM by hand: {hits}")

    def test_live_svg_stream_sends_clean_contiguous_deltas(self):
        from types import SimpleNamespace

        from unlimited_svg.live_preview import EVENT, LiveSVGStream

        class Server:
            def __init__(self, client_id):
                self.client_id, self.last_node_id, self.sent = client_id, "7", []

            def send_sync(self, event, data, sid=None):
                self.sent.append((event, dict(data), sid))

        # Byte-level stand-in: one token per UTF-8 byte, so multi-byte characters split.
        byte_tok = SimpleNamespace(decode=lambda ids, skip_special_tokens=False: bytes(ids).decode("utf-8", errors="replace"))
        text = '<svg viewBox="0 0 8 8"><text>Héllo 日本 ✓</text><path d="M1 2"/></svg>'
        ids = list(text.encode("utf-8"))

        srv = Server("client-a")
        live = LiveSVGStream(byte_tok, "7", min_interval=0.0, server=srv)
        live.start()
        generated: list[int] = []
        for i in range(0, len(ids), 3):
            generated.extend(ids[i : i + 3])
            live(generated)
        live.finish(text, len(ids), "svg_close")

        kinds = [d["kind"] for _, d, _ in srv.sent]
        self.assertEqual(kinds[0], "start")
        self.assertEqual(kinds[-1], "done")
        self.assertTrue(all(e == EVENT and sid == "client-a" and d["node"] == "7" for e, d, sid in srv.sent))
        deltas = [d for _, d, _ in srv.sent if d["kind"] == "delta"]
        streamed, offset = "", 0
        for d in deltas:
            self.assertEqual(d["offset"], offset)
            self.assertNotIn("�", d["text"])
            streamed += d["text"]
            offset += len(d["text"])
        self.assertEqual(streamed, text)
        self.assertFalse(live.active)

        # No client attached (API run, tests): nothing is sent and the engine gets no callback.
        quiet = Server(None)
        idle = LiveSVGStream(byte_tok, "7", server=quiet)
        idle.start()
        idle(ids)
        idle.finish(text, len(ids), "svg_close")
        self.assertFalse(idle.active)
        self.assertEqual(quiet.sent, [])

        # Throttled: within min_interval only the start event goes out.
        slow_srv = Server("client-b")
        slow = LiveSVGStream(byte_tok, "7", min_interval=60.0, server=slow_srv)
        slow.start()
        slow(ids)
        self.assertEqual([d["kind"] for _, d, _ in slow_srv.sent], ["start"])

    def test_loop_watchdog_matches_block_reference(self):
        # The watchdog runs on the host between GPU decode steps, so it uses a fast pre-check;
        # it must flag exactly what the plain "last R blocks of period p are equal" rule flags.
        import random

        def reference(seq, min_period=8, max_period=128, min_repeats=6):
            seq = seq[-max_period * (min_repeats + 1) :]
            n = len(seq)
            if n < min_period * min_repeats:
                return False
            for p in range(min_period, min(max_period, n // min_repeats) + 1):
                unit = seq[n - p :]
                if all(seq[n - r * p : n - (r - 1) * p] == unit for r in range(2, min_repeats + 1)):
                    return True
            return False

        rng = random.Random(3)
        detections = 0
        for _ in range(40):
            wd, seen, stream = LoopWatchdog(), [], []
            while len(stream) < 1500:
                if rng.random() < 0.6:
                    unit = [rng.randrange(4) for _ in range(rng.randrange(1, 140))]
                    stream += unit * rng.randrange(1, 10)
                else:
                    stream += [rng.randrange(4) for _ in range(rng.randrange(1, 200))]
            i = 0
            while i < len(stream):
                toks = stream[i : i + rng.choice([1, 2, 3, 4])]
                i += len(toks)
                seen += toks
                expected = reference(seen)
                detections += expected
                self.assertEqual(wd.update(toks), expected)
        self.assertGreater(detections, 0)

    def test_dynamic_vram_contract(self):
        # The Triton MoE kernel reads the canonical bank layout, so banks may only be offered to
        # ComfyUI's GEMV relayout when that kernel is not in use.
        self.assertFalse(build_unlimited_svg_ops(None, torch.bfloat16, pack_moe_banks=False).MoEExperts.comfy_gemv_optimized)
        self.assertTrue(build_unlimited_svg_ops(None, torch.bfloat16, pack_moe_banks=True).MoEExperts.comfy_gemv_optimized)
        self.assertFalse(
            build_unlimited_svg_ops(None, torch.bfloat16, compute_mode="full_precision_mm", pack_moe_banks=True).MoEExperts.comfy_gemv_optimized
        )
        # Decoder layers are the dynamic-VRAM units (one VBAR block and one CUDA graph per layer).
        model = UnlimitedSVGForCausalLM(
            UnlimitedSVGConfig(), device="meta", dtype=torch.bfloat16, operations=build_unlimited_svg_ops(None, torch.bfloat16)
        )
        units, last_units = model.get_dynamic_vram__units()
        self.assertEqual(units, list(model.model.layers))
        self.assertEqual(last_units, [])

    def test_decoder_fit_gate_counts_missing_weights_budget_and_reserve(self):
        # The whole-decoder pin is attempted only when ComfyUI reports room for the weights not
        # yet resident, the decode budget and ComfyUI's own reserve.
        from types import SimpleNamespace
        from unittest import mock

        from unlimited_svg.loader import UnlimitedSVGHandle

        config = UnlimitedSVGConfig()
        mib = 1024 ** 2
        budget = estimate_decode_memory(config, 4096, "bf16", torch.bfloat16)
        handle = SimpleNamespace(
            decoder_patcher=SimpleNamespace(model_size=lambda: 1000 * mib, loaded_size=lambda: 400 * mib, load_device=torch.device("cpu")),
            config=config,
            compute_dtype=torch.bfloat16,
            resolved_kv_dtype=lambda: "bf16",
        )
        need = 600 * mib + budget + 100 * mib
        with mock.patch.object(mm, "extra_reserved_memory", return_value=100 * mib):
            for free, fits in ((need, True), (need - 1, False)):
                with mock.patch.object(mm, "get_free_memory", return_value=free):
                    self.assertEqual(UnlimitedSVGHandle.decoder_fits_vram(handle, 4096), fits)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU kernel and 4-variant round-trip tests")
class TestUnlimitedSVGCUDA(unittest.TestCase):

    def test_comfy_tracks_and_evicts_both_roots(self):
        device = torch.device("cuda")
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "raw"
            _make_tiny_raw_checkpoint(src_dir, dtype=torch.bfloat16)
            out_file = Path(tmp) / _Q_MOD.VARIANT_FILENAMES["hybrid_w4a8"]
            _Q_MOD.build_variant(source_dir=src_dir, output_path=out_file, variant="hybrid_w4a8", devices=[device], use_pure=True)
            handle = load_unlimited_svg_model(str(out_file), compute_dtype=torch.bfloat16)
            self.assertIsNot(handle.decoder_patcher, handle.vision_patcher)
            dec_params = {id(p) for p in handle.model.parameters()}
            self.assertTrue(dec_params.isdisjoint(id(p) for p in handle.vision.parameters()))

            handle.load_vision(64)
            device = handle.load_decoder(64)  # ComfyUI's indexed device (cuda:0), as the engine uses
            loaded = mm.loaded_models()
            self.assertIn(handle.vision_patcher, loaded)
            self.assertIn(handle.decoder_patcher, loaded)
            self.assertTrue(handle.decoder_weights_static())
            self.assertEqual(next(handle.model.model.layers.parameters()).device.type, "cuda")

            # free_memory honours keep_loaded for this decoder but may drop the vision tower.
            handle.free_memory_for(1 << 50, device)
            self.assertIn(handle.decoder_patcher, mm.loaded_models())
            self.assertNotIn(handle.vision_patcher, mm.loaded_models())

            # Another model needing the room evicts the decoder too: nothing stays hidden in VRAM.
            mm.free_memory(1 << 50, device)
            self.assertNotIn(handle.decoder_patcher, mm.loaded_models())
            self.assertEqual(next(handle.model.model.layers.parameters()).device.type, "cpu")

            # A lowvram (partially loaded) decoder must not be CUDA-graphed.
            handle.load_decoder(64)
            handle.decoder_patcher.model.model_lowvram = True
            self.assertFalse(handle.decoder_weights_static())
            vis = torch.randn((1, 1 + 4 * 5, 256), device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                _raw, stats = run_unlimited_svg_generation(
                    model=handle.model, tokenizer=handle.tokenizer, vision_embeds=vis,
                    max_new_tokens=8, temperature=0.0, kv_dtype="bf16", use_cuda_graph=True,
                    anti_loop_guard=False, stop_on_svg_close=False,
                    static_weights=handle.decoder_weights_static(),
                )
            self.assertFalse(stats.used_cuda_graph)
            handle.decoder_patcher.model.model_lowvram = False
            del handle
            mm.unload_all_models()

    def test_sam_triton_rel_pos_attention_matches_dense(self):
        device = torch.device("cuda")
        torch.manual_seed(0)
        b, heads, h, w, d = 1, 4, 16, 16, 64
        seq = h * w
        q = torch.randn(b, heads, seq, d, device=device, dtype=torch.bfloat16)
        k = torch.randn(b, heads, seq, d, device=device, dtype=torch.bfloat16)
        v = torch.randn(b, heads, seq, d, device=device, dtype=torch.bfloat16)
        rph = torch.randn(2 * h - 1, d, device=device, dtype=torch.bfloat16) * 0.1
        rpw = torch.randn(2 * w - 1, d, device=device, dtype=torch.bfloat16) * 0.1

        rel_h, rel_w = _compute_rel_hw(q.reshape(b * heads, seq, d), rph, rpw, h, w)
        dense_bias = (rel_h.view(b, heads, seq, h, 1) + rel_w.view(b, heads, seq, 1, w)).reshape(b, heads, seq, seq)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_bias)

        tiled = _tiled_rel_pos_sdpa(q, k, v, rel_h, rel_w, h, w, q_chunk=64)
        self.assertLess((tiled - ref).abs().max().item(), 2e-2)

        self.assertTrue(triton_sam_attn_available(q))
        tri = sam_decomposed_rel_pos_attention(q, k, v, rel_h, rel_w, h, w)
        self.assertLess((tri - ref).abs().max().item(), 2e-2)

    def test_triton_split_kv_flash_decode_bf16_int8_fp8(self):
        device = torch.device("cuda")
        torch.manual_seed(1)
        b, h, cap, d = 1, 10, 512, 128
        kv_len = 300
        q = torch.randn(b, h, 4, d, device=device, dtype=torch.bfloat16)
        k = torch.randn(b, h, cap, d, device=device, dtype=torch.bfloat16)
        v = torch.randn(b, h, cap, d, device=device, dtype=torch.bfloat16)
        kv_lengths = torch.tensor([kv_len], device=device, dtype=torch.int32)

        # Causal staircase reference
        prefix = kv_len - 4
        mask = torch.ones((4, kv_len), dtype=torch.bool, device=device)
        mask[:, prefix:] = torch.tril(torch.ones((4, 4), dtype=torch.bool, device=device))
        ref = F.scaled_dot_product_attention(q, k[:, :, :kv_len], v[:, :, :kv_len], attn_mask=mask)
        ref = ref.transpose(1, 2).reshape(b, 4, h * d)

        self.assertTrue(triton_split_kv_available(q))
        out_bf16 = triton_split_kv_flash_decode(q, k, v, kv_lengths, num_splits=8)
        self.assertLess((out_bf16 - ref).abs().max().item(), 2e-2)

        # INT8 quantized KV cache
        ks = (k.float().abs().amax(dim=-1).clamp(min=1e-6) / 127.0).to(torch.float16)
        vs = (v.float().abs().amax(dim=-1).clamp(min=1e-6) / 127.0).to(torch.float16)
        kq = (k.float() / ks.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        vq = (v.float() / vs.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        out_int8 = triton_split_kv_flash_decode(q, kq, vq, kv_lengths, k_scale=ks, v_scale=vs, num_splits=8)
        rel_err = (out_int8 - ref).float().norm() / ref.float().norm()
        self.assertLess(float(rel_err), 0.03)

        # FP8-E4M3 quantized KV cache (exercises the SM 8.0+ L1 LUT path)
        if hasattr(torch, "float8_e4m3fn"):
            ks8 = (k.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).to(torch.float16)
            vs8 = (v.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).to(torch.float16)
            kq8 = (k.float() / ks8.float().unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            vq8 = (v.float() / vs8.float().unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            out_fp8 = triton_split_kv_flash_decode(q, kq8, vq8, kv_lengths, k_scale=ks8, v_scale=vs8, num_splits=8)
            rel_err_fp8 = (out_fp8 - ref).float().norm() / ref.float().norm()
            self.assertLess(float(rel_err_fp8), 0.06)

    def test_all_four_variants_quantize_load_triton_moe_cudagraph_and_speculative_exactness(self):
        device = torch.device("cuda")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_dir = tmp_dir / "raw_source"
            out_dir = tmp_dir / "outputs"
            _make_tiny_raw_checkpoint(src_dir, dtype=torch.bfloat16)

            # Test loading raw unconverted checkpoint directly first.
            raw_handle = load_unlimited_svg_model(
                str(src_dir / "model-00001-of-000001.safetensors"),
                compute_dtype=torch.bfloat16,
                kv_dtype="bf16",
                moe_kernel="auto_fused_triton",
            )
            self.assertEqual(raw_handle.config.moe_down_in_features, 128)
            del raw_handle

            # Build all 4 variants using pure-PyTorch path (validating Kaggle path too!).
            for variant in ("bf16", "int8_convrot", "quality_w6a8", "hybrid_w4a8"):
                out_file = out_dir / _Q_MOD.VARIANT_FILENAMES[variant]
                rep = _Q_MOD.build_variant(
                    source_dir=src_dir,
                    output_path=out_file,
                    variant=variant,
                    devices=[device],
                    use_pure=True,
                )
                self.assertTrue(out_file.is_file())
                expected_down_k = 128 if variant == "bf16" else 256
                self.assertEqual(rep["moe_down_in_features"], expected_down_k)

                handle = load_unlimited_svg_model(
                    str(out_file),
                    compute_dtype=torch.bfloat16,
                    kv_dtype="int8" if variant == "hybrid_w4a8" else "bf16",
                    moe_kernel="auto_fused_triton",
                    device_strategy="full_gpu",
                )
                self.assertEqual(handle.config.moe_down_in_features, expected_down_k)

                # Verify DeepEncoder forward through ComfyUI-managed residency.
                dummy_img = torch.rand((1, 64, 64, 3), dtype=torch.float32)
                img_t, _ = prepare_image_for_deepencoder(dummy_img, target_size=64)
                vis_dev = handle.load_vision(64)
                self.assertIn(handle.vision_patcher, mm.loaded_models())
                vis = handle.vision.encode_image(img_t.to(device=vis_dev, dtype=torch.bfloat16), use_triton=True)
                self.assertEqual(vis.shape[0], 1)
                self.assertEqual(vis.shape[2], 256)
                vis_cpu = vis.detach().cpu()

                # Verify Triton grouped MoE (fed by the cast-context banks) matches the sorted reference.
                handle.load_decoder(64)
                self.assertIn(handle.decoder_patcher, mm.loaded_models())
                self.assertTrue(handle.decoder_weights_static())
                moe_layer = handle.model.model.layers[1].mlp
                x_probe = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
                self.assertTrue(triton_moe_supported(moe_layer.experts.gate_up_proj, moe_layer.experts.down_proj, x_probe))
                topk_idx, topk_w = moe_layer._route(x_probe)
                y_tri = moe_layer._forward_triton(x_probe, topk_idx, topk_w)
                self.assertIsNotNone(y_tri)
                y_direct = triton_moe_decode(
                    x_probe, topk_idx, topk_w,
                    moe_layer.experts.gate_up_proj, moe_layer.experts.down_proj,
                    moe_layer.moe_intermediate_size,
                )
                self.assertTrue(torch.equal(y_tri, y_direct))
                y_ref = moe_layer._forward_sorted_experts(x_probe, topk_idx, topk_w)
                moe_rel_err = (y_tri - y_ref).float().norm() / y_ref.float().norm().clamp(min=1e-6)
                self.assertLess(float(moe_rel_err), 0.025, f"{variant} Triton MoE drift too high: {moe_rel_err:.4f}")

                # Verify greedy exactness: eager non-speculative vs CUDA-graphed speculative!
                vis_dev = vis_cpu.to(device=device, dtype=torch.bfloat16)
                with torch.inference_mode():
                    raw_eager, stats_eager = run_unlimited_svg_generation(
                        model=handle.model,
                        tokenizer=handle.tokenizer,
                        vision_embeds=vis_dev,
                        prompt="<image> SVG:",
                        max_new_tokens=20,
                        temperature=0.0,
                        kv_dtype=handle.kv_dtype,
                        speculative_mode="off",
                        use_cuda_graph=False,
                        use_triton_moe=True,
                        anti_loop_guard=False,
                        stop_on_svg_close=False,
                    )
                    raw_fast, stats_fast = run_unlimited_svg_generation(
                        model=handle.model,
                        tokenizer=handle.tokenizer,
                        vision_embeds=vis_dev,
                        prompt="<image> SVG:",
                        max_new_tokens=20,
                        temperature=0.0,
                        kv_dtype=handle.kv_dtype,
                        speculative_mode="auto_svg_ngram_trie",
                        use_cuda_graph=True,
                        use_triton_moe=True,
                        anti_loop_guard=False,
                        stop_on_svg_close=False,
                    )
                self.assertTrue(stats_fast.used_cuda_graph, f"{variant} should capture CUDA graph")
                self.assertEqual(
                    raw_eager,
                    raw_fast,
                    f"{variant} CUDA-graphed speculative output must exactly match eager greedy output",
                )
                del handle
                mm.unload_all_models()

    def test_pinned_run_unpins_when_kv_growth_needs_room(self):
        # The whole-decoder pin is sized for the starting KV tier. When a later growth cannot get
        # memory while pinned, the engine must release the pin and keep decoding (not stop early),
        # producing what an unpinned run with the same KV tiers produces.
        from unittest import mock

        import unlimited_svg.engine as engine
        from unlimited_svg.kv_cache import TieredKVCache
        from unlimited_svg.svg_utils import prepare_image_for_deepencoder

        dev = torch.device("cuda")
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            _make_tiny_raw_checkpoint(src)
            out_file = out / _Q_MOD.VARIANT_FILENAMES["hybrid_w4a8"]
            _Q_MOD.build_variant(source_dir=src, output_path=out_file, variant="hybrid_w4a8", devices=[dev], use_pure=True)
            handle = load_unlimited_svg_model(
                str(out_file), compute_dtype=torch.bfloat16, kv_dtype="bf16", device_strategy="full_gpu"
            )
            img_t, _ = prepare_image_for_deepencoder(torch.rand((1, 64, 64, 3)), target_size=64)
            handle.load_vision(64)
            vis = handle.vision.encode_image(img_t.to(device=dev, dtype=torch.bfloat16), use_triton=True)
            handle.load_decoder(64)
            vis = vis.to(device=dev, dtype=torch.bfloat16)

            def small_tiers(required, max_capacity):
                return min(max_capacity, (required + 127) // 128 * 128)

            kwargs = dict(
                max_new_tokens=160, temperature=0.0, kv_dtype="bf16", speculative_mode="off",
                use_triton_moe=True, anti_loop_guard=False, stop_on_svg_close=False,
            )
            real_grow = TieredKVCache.grow
            calls = {"grow": 0, "release": 0}

            def grow_oom_once(cache, new_cap):
                calls["grow"] += 1
                if calls["grow"] == 1:
                    raise torch.cuda.OutOfMemoryError("synthetic KV growth OOM")
                return real_grow(cache, new_cap)

            def release_pin():
                calls["release"] += 1

            with torch.inference_mode(), mock.patch.object(engine, "INITIAL_KV_NEW_TOKENS", 16), \
                    mock.patch.object(engine, "pick_capacity_tier", side_effect=small_tiers):
                [(ref_text, ref_stats)] = engine._generate(handle.model, handle.tokenizer, vis, use_cuda_graph=False, **kwargs)
                with mock.patch.object(TieredKVCache, "grow", grow_oom_once):
                    [(text, stats)] = engine._generate(
                        handle.model, handle.tokenizer, vis, use_cuda_graph=True, static_weights=True,
                        release_pin=release_pin, **kwargs,
                    )

        self.assertEqual(calls["release"], 1)
        self.assertTrue(stats.used_cuda_graph)  # whole-model graphs ran before the switch
        self.assertGreaterEqual(calls["grow"], 2)
        self.assertNotEqual(stats.stopped_reason, "out_of_memory")
        self.assertEqual(stats.generated_tokens, ref_stats.generated_tokens)
        self.assertEqual(text, ref_text)

    def test_candidates_share_prefill_and_match_standalone_runs(self):
        # Every Best-of-N candidate must equal a standalone run with that candidate's settings, so the
        # rolled-back prompt KV state is exact (greedy graphs -> sampled graphs switch included).
        device = torch.device("cuda")
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "raw"
            _make_tiny_raw_checkpoint(src_dir, dtype=torch.bfloat16)
            out_file = Path(tmp) / _Q_MOD.VARIANT_FILENAMES["hybrid_w4a8"]
            _Q_MOD.build_variant(source_dir=src_dir, output_path=out_file, variant="hybrid_w4a8", devices=[device], use_pure=True)
            handle = load_unlimited_svg_model(str(out_file), compute_dtype=torch.bfloat16)
            handle.load_decoder(64)
            torch.manual_seed(0)
            vis = torch.randn((1, 1 + 4 * 5, 256), device=device, dtype=torch.bfloat16)
            common = dict(
                model=handle.model, tokenizer=handle.tokenizer, vision_embeds=vis, max_new_tokens=24,
                kv_dtype="int8", use_cuda_graph=True, anti_loop_guard=False, stop_on_svg_close=False,
            )
            with torch.inference_mode():
                rollouts = run_unlimited_svg_candidates(**common, temperature=0.0, seed=5, num_candidates=3)
                solo = [
                    run_unlimited_svg_generation(**common, temperature=0.0, seed=5),
                    run_unlimited_svg_generation(**common, temperature=0.35, seed=5 + 1009),
                    run_unlimited_svg_generation(**common, temperature=0.45, seed=5 + 2018),
                ]
            self.assertEqual(len(rollouts), 3)
            self.assertTrue(all(st.used_cuda_graph for _, st in rollouts))
            for i, ((text, stats), (ref_text, ref_stats)) in enumerate(zip(rollouts, solo)):
                self.assertEqual(text, ref_text, f"candidate {i} diverged from its standalone run")
                self.assertEqual(stats.generated_tokens, ref_stats.generated_tokens)
            del handle, common, rollouts, solo
            mm.unload_all_models()

    def test_cuda_malloc_async_cudagraph_with_triton_and_cpu_embed(self):
        """Regression test: ComfyUI's default --cuda-malloc (cudaMallocAsync) + Triton + CUDAGraph."""
        import os
        import subprocess

        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
        extra_pp = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "tests")])
        env["PYTHONPATH"] = f"{extra_pp}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else extra_pp
        script = (
            "import tempfile, torch\n"
            "from pathlib import Path\n"
            "from test_unlimited_svg import _Q_MOD, _make_tiny_raw_checkpoint\n"
            "from unlimited_svg.engine import run_unlimited_svg_generation\n"
            "from unlimited_svg.loader import load_unlimited_svg_model\n"
            "from unlimited_svg.svg_utils import prepare_image_for_deepencoder\n"
            "assert torch.cuda.get_allocator_backend() == 'cudaMallocAsync'\n"
            "dev = torch.device('cuda')\n"
            "with tempfile.TemporaryDirectory() as td:\n"
            "    src, out = Path(td) / 'src', Path(td) / 'out'\n"
            "    _make_tiny_raw_checkpoint(src)\n"
            "    out_file = out / _Q_MOD.VARIANT_FILENAMES['hybrid_w4a8']\n"
            "    _Q_MOD.build_variant(source_dir=src, output_path=out_file, variant='hybrid_w4a8', devices=[dev], use_pure=True)\n"
            "    handle = load_unlimited_svg_model(\n"
            "        str(out_file), compute_dtype=torch.bfloat16,\n"
            "        kv_dtype='int8', moe_kernel='auto_fused_triton',\n"
            "        device_strategy='lowvram_cpu_embed',\n"
            "    )\n"
            "    img_t, _ = prepare_image_for_deepencoder(torch.rand((1, 64, 64, 3)), target_size=64)\n"
            "    handle.load_vision(64)\n"
            "    vis = handle.vision.encode_image(img_t.to(device=dev, dtype=torch.bfloat16), use_triton=True).detach().cpu()\n"
            "    handle.load_decoder(64)\n"
            "    vis_dev = vis.to(device=dev, dtype=torch.bfloat16)\n"
            "    with torch.inference_mode():\n"
            "        raw_eager, _ = run_unlimited_svg_generation(\n"
            "            model=handle.model, tokenizer=handle.tokenizer, vision_embeds=vis_dev,\n"
            "            max_new_tokens=16, temperature=0.0, kv_dtype='int8',\n"
            "            speculative_mode='off', use_cuda_graph=False, use_triton_moe=True,\n"
            "            anti_loop_guard=False, stop_on_svg_close=False, cpu_embed=True,\n"
            "        )\n"
            "        raw_fast, stats_fast = run_unlimited_svg_generation(\n"
            "            model=handle.model, tokenizer=handle.tokenizer, vision_embeds=vis_dev,\n"
            "            max_new_tokens=16, temperature=0.0, kv_dtype='int8',\n"
            "            speculative_mode='auto_svg_ngram_trie', use_cuda_graph=True, use_triton_moe=True,\n"
            "            anti_loop_guard=False, stop_on_svg_close=False, cpu_embed=True,\n"
            "        )\n"
            "    assert stats_fast.used_cuda_graph is True\n"
            "    assert raw_eager == raw_fast, f'Mismatch: {raw_eager!r} != {raw_fast!r}'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res.returncode,
            0,
            f"cudaMallocAsync CUDAGraph subprocess failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
