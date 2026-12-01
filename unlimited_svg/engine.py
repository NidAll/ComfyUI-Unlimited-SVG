"""High-speed Unlimited-SVG decode engine with CUDA graphs, tiered KV cache, and SVG speculation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, Optional

import torch

import comfy.model_management as mm
import comfy.utils

from .config import DEFAULT_IMAGE_TOKEN, DEFAULT_PROMPT, DEFAULT_STOP_STR, UnlimitedSVGConfig
from .decoder import UnlimitedSVGForCausalLM, build_rope_tables
from .kv_cache import MAX_SPEC_ROWS, TieredKVCache, pick_capacity_tier
from .speculative import (
    LoopWatchdog,
    SVGDrafter,
    _filter_probs,
    verify_draft_greedy,
    verify_draft_greedy_ids,
    verify_draft_sampled,
)

_LOGGER = logging.getLogger(__name__)
_PBAR_BATCH_TOKENS = 32


@dataclass
class GenerationStats:
    prompt_tokens: int
    generated_tokens: int
    elapsed_seconds: float
    prefill_seconds: float
    decode_seconds: float
    tokens_per_second: float
    speculative_steps: int
    speculative_proposed: int
    speculative_accepted: int
    stopped_reason: str
    kv_dtype: str
    used_cuda_graph: bool

    def to_dict(self) -> dict[str, Any]:
        accept_rate = (
            self.speculative_accepted / self.speculative_proposed
            if self.speculative_proposed > 0
            else 0.0
        )
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "prefill_seconds": round(self.prefill_seconds, 3),
            "decode_seconds": round(self.decode_seconds, 3),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "speculative_steps": self.speculative_steps,
            "speculative_proposed": self.speculative_proposed,
            "speculative_accepted": self.speculative_accepted,
            "speculative_accept_rate": round(accept_rate, 3),
            "stopped_reason": self.stopped_reason,
            "kv_dtype": self.kv_dtype,
            "used_cuda_graph": self.used_cuda_graph,
        }


def build_prompt_tokens(
    tokenizer,
    config: UnlimitedSVGConfig,
    num_vision_tokens: int,
    prompt: str = DEFAULT_PROMPT,
) -> tuple[list[int], list[bool]]:
    """Build `[BOS] + text/image_placeholder` token sequence matching official Unlimited-SVG."""
    if DEFAULT_IMAGE_TOKEN not in prompt:
        prompt = f"{DEFAULT_IMAGE_TOKEN} {prompt}"

    splits = prompt.split(DEFAULT_IMAGE_TOKEN)
    token_ids: list[int] = [config.bos_token_id]
    image_mask: list[bool] = [False]

    for idx, piece in enumerate(splits):
        if piece:
            ids = tokenizer.encode(piece, add_special_tokens=False)
            token_ids.extend(ids)
            image_mask.extend([False] * len(ids))
        if idx < len(splits) - 1:
            token_ids.extend([config.image_token_id] * num_vision_tokens)
            image_mask.extend([True] * num_vision_tokens)

    return token_ids, image_mask


class _GraphBucket:
    """Single captured CUDA graph for fixed decode/verify width `width` (`1, 2, 4`)."""

    def __init__(
        self,
        model: UnlimitedSVGForCausalLM,
        kv_cache: TieredKVCache,
        rope_table: torch.Tensor,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
        use_triton_moe: bool,
        cpu_embed: bool,
        greedy: bool = False,
    ):
        self.width = width
        self.device = device
        self.cpu_embed = cpu_embed
        self.greedy = greedy
        self.input_ids = torch.zeros((1, width), dtype=torch.long, device=device)
        self.input_embeds = torch.zeros((1, width, model.config.hidden_size), dtype=dtype, device=device)
        self.pos_ids = torch.zeros((width,), dtype=torch.long, device=device)
        self.logits = None if greedy else torch.zeros((1, width, model.config.vocab_size), dtype=dtype, device=device)
        self.argmax_ids = torch.zeros((1, width), dtype=torch.long, device=device) if greedy else None

        # Pre-allocated pinned host staging buffers avoid per-step pageable transfers.
        self._host_tok = torch.zeros((width,), dtype=torch.long)
        if cpu_embed:
            self._host_embeds = torch.empty((width, model.config.hidden_size), dtype=dtype, pin_memory=True)
            self._host_ids = None
        else:
            self._host_embeds = None
            self._host_ids = torch.empty((1, width), dtype=torch.long, pin_memory=True)

        def step():
            x = self.input_embeds if cpu_embed else model.model.embed_ids(self.input_ids, out_dtype=dtype, cpu_embed=False)
            freqs_cis = rope_table.index_select(0, self.pos_ids)
            h = model.model.forward_decoder(
                x,
                freqs_cis=freqs_cis,
                kv_cache=kv_cache,
                tree_mask=None,
                use_triton_moe=use_triton_moe,
            )
            proj = model.project_logits(h)
            if greedy:
                torch.argmax(proj, dim=-1, out=self.argmax_ids)
            else:
                self.logits.copy_(proj)

        # Preserve cache contents across warmup + capture.
        saved_idx = kv_cache.index
        saved_len = kv_cache.kv_lengths.clone()
        kv_cache.prepare_step(width)
        self.pos_ids.copy_(kv_cache.write_positions[:width])

        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.current_stream(device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            step()
        torch.cuda.current_stream(device).wait_stream(stream)

        kv_cache.index = saved_idx
        kv_cache.kv_lengths.copy_(saved_len)

    def _prepare_inputs(self, model: UnlimitedSVGForCausalLM, tokens: list[int], kv_cache: TieredKVCache, dtype: torch.dtype) -> None:
        kv_cache.prepare_step(self.width)
        self.pos_ids.copy_(kv_cache.write_positions[: self.width])
        if self.cpu_embed:
            for i, t in enumerate(tokens):
                self._host_tok[i] = t
            rows = model.model.embed_tokens.host_rows(self._host_tok, out_dtype=dtype)
            self._host_embeds.copy_(rows)
            self.input_embeds[0].copy_(self._host_embeds, non_blocking=True)
        else:
            for i, t in enumerate(tokens):
                self._host_ids[0, i] = t
            self.input_ids.copy_(self._host_ids, non_blocking=True)

    def replay_greedy(
        self,
        model: UnlimitedSVGForCausalLM,
        tokens: list[int],
        kv_cache: TieredKVCache,
        dtype: torch.dtype,
    ) -> list[int]:
        self._prepare_inputs(model, tokens, kv_cache, dtype)
        self.graph.replay()
        return self.argmax_ids[0].tolist()

    def replay_logits(
        self,
        model: UnlimitedSVGForCausalLM,
        tokens: list[int],
        kv_cache: TieredKVCache,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        self._prepare_inputs(model, tokens, kv_cache, dtype)
        self.graph.replay()
        return self.logits


def _sample_single(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
    generator: Optional[torch.Generator],
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d).item())
    probs = _filter_probs(logits_1d.float().unsqueeze(0) / max(temperature, 1e-5), top_p=top_p, top_k=top_k)
    return int(torch.multinomial(probs[0], num_samples=1, generator=generator).item())


def run_unlimited_svg_generation(
    model: UnlimitedSVGForCausalLM,
    tokenizer,
    vision_embeds: torch.Tensor,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 16384,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    kv_dtype: str = "auto",
    speculative_mode: str = "auto_svg_ngram_trie",
    use_cuda_graph: bool = True,
    use_triton_moe: bool = True,
    anti_loop_guard: bool = True,
    stop_on_svg_close: bool = True,
    cpu_embed: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[str, GenerationStats]:
    """Execute prefill + high-speed autoregressive SVG decoding on `vision_embeds [1, N_vis, D]`."""
    t_start = time.perf_counter()
    config = model.config
    device = vision_embeds.device
    dtype = vision_embeds.dtype
    is_cuda = device.type == "cuda"
    is_greedy = temperature <= 0.0

    # Build prompt IDs and scatter visual embeddings into `<image>` placeholder slots.
    num_vis = int(vision_embeds.shape[1])
    prompt_ids, image_mask_list = build_prompt_tokens(tokenizer, config, num_vis, prompt=prompt)
    prompt_len = len(prompt_ids)
    max_total = min(config.max_position_embeddings, prompt_len + max_new_tokens + MAX_SPEC_ROWS)
    effective_max_new = max(1, min(max_new_tokens, config.max_position_embeddings - prompt_len - 1))

    prompt_ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    inputs_embeds = model.model.embed_ids(prompt_ids_t, out_dtype=dtype, cpu_embed=cpu_embed).clone()
    img_mask_t = torch.tensor(image_mask_list, dtype=torch.bool, device=device)
    inputs_embeds[0, img_mask_t] = vision_embeds[0].to(device=device, dtype=dtype)

    # Allocate tiered KV cache (grows dynamically if an SVG crosses 4K/8K/16K).
    initial_cap = pick_capacity_tier(prompt_len + min(effective_max_new, 2048) + MAX_SPEC_ROWS, max_total)
    kv_cache = TieredKVCache(
        num_layers=config.num_hidden_layers,
        batch_size=1,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        capacity=initial_cap,
        device=device,
        compute_dtype=dtype,
        kv_dtype=kv_dtype,
    )
    rope_table = build_rope_tables(max_total, config.head_dim, config.rope_theta, device)

    # --- Prefill ---
    t_pre0 = time.perf_counter()
    h_pre = model.model.forward_decoder(
        inputs_embeds,
        freqs_cis=rope_table[:prompt_len],
        kv_cache=kv_cache,
        tree_mask=None,
        use_triton_moe=False,
    )
    kv_cache.advance(prompt_len)
    first_logits = model.project_logits(h_pre[:, -1:])[0, 0]
    if is_cuda:
        torch.cuda.synchronize(device)
    t_prefill = time.perf_counter() - t_pre0

    generator = torch.Generator(device=device).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF) if not is_greedy else None
    first_tok = _sample_single(first_logits, temperature, top_p, top_k, generator)

    generated: list[int] = [first_tok]
    eos_id = config.eos_token_id
    # Use bucketed widths {1, 2, 4} (max_draft=3): matches grouped MoE & limits graphs to 3 buckets!
    drafter = SVGDrafter(
        tokenizer=tokenizer,
        mode=speculative_mode,
        max_draft=3,
        max_ngram=4,
        min_ngram=2,
        bucket_widths=True,
    )
    drafter.observe([first_tok])
    watchdog = LoopWatchdog(enabled=anti_loop_guard)
    watchdog.update([first_tok])

    # Only decode tail text to check `</svg>` when an emitted token actually contains `>`.
    close_angle_ids: Optional[frozenset[int]] = getattr(tokenizer, "close_angle_ids", None) if stop_on_svg_close else None

    # Only capture graphs when all decoder weights are CUDA-resident, GPU graphs are allowed,
    # and MoE layers use the zero-sync Triton kernel (not Python .tolist() expert loops).
    graph_ok = (
        use_cuda_graph
        and use_triton_moe
        and is_cuda
        and not getattr(mm.args, "disable_cuda_graphs", False)
    )
    if graph_ok:
        for layer in model.model.layers:
            if layer.is_moe:
                from .kernels_triton import triton_moe_supported

                probe = torch.empty((1, config.hidden_size), dtype=dtype, device=device)
                if not triton_moe_supported(layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj, probe):
                    graph_ok = False
                    break

    graphs: dict[int, _GraphBucket] = {}
    used_cuda_graph_any = False

    def clear_graphs() -> None:
        if graphs:
            if is_cuda:
                torch.cuda.synchronize(device)
            graphs.clear()

    def get_graph(width: int) -> Optional[_GraphBucket]:
        nonlocal graph_ok, used_cuda_graph_any
        if not graph_ok:
            return None
        g = graphs.get(width)
        if g is None:
            try:
                g = _GraphBucket(
                    model=model,
                    kv_cache=kv_cache,
                    rope_table=rope_table,
                    width=width,
                    device=device,
                    dtype=dtype,
                    use_triton_moe=use_triton_moe,
                    cpu_embed=cpu_embed,
                    greedy=is_greedy,
                )
            except Exception as exc:
                _LOGGER.warning(
                    "Unlimited-SVG CUDA graph capture failed for width=%d (%s: %s); falling back to eager decode.",
                    width,
                    type(exc).__name__,
                    exc,
                )
                graph_ok = False
                clear_graphs()
                return None
            graphs[width] = g
            used_cuda_graph_any = True
        return g

    def forward_step_eager(tokens: list[int]) -> torch.Tensor:
        w = len(tokens)
        kv_cache.prepare_step(w)
        pos = kv_cache.write_positions[:w]
        tok_t = torch.tensor([tokens], dtype=torch.long, device=device)
        x = model.model.embed_ids(tok_t, out_dtype=dtype, cpu_embed=cpu_embed)
        h = model.model.forward_decoder(
            x,
            freqs_cis=rope_table.index_select(0, pos),
            kv_cache=kv_cache,
            tree_mask=None,
            use_triton_moe=use_triton_moe,
        )
        return model.project_logits(h)

    pbar = comfy.utils.ProgressBar(effective_max_new)
    pbar.update(1)
    pbar_pending = 0
    if progress_callback is not None:
        progress_callback(1, effective_max_new)

    spec_steps = 0
    spec_proposed = 0
    spec_accepted = 0
    stopped_reason = "max_tokens"

    t_dec0 = time.perf_counter()
    try:
        if first_tok == eos_id:
            stopped_reason = "eos"
        else:
            while len(generated) < effective_max_new:
                mm.throw_exception_if_processing_interrupted()

                remaining = effective_max_new - len(generated)
                draft = drafter.propose(max_len=min(3, remaining - 1)) if remaining > 1 else []
                step_width = 1 + len(draft)

                # Grow KV cache tier if needed (invalidating graphs since backing pointers change).
                if kv_cache.index + step_width > kv_cache.capacity:
                    new_cap = pick_capacity_tier(kv_cache.index + step_width + 1024, max_total)
                    if kv_cache.grow(new_cap):
                        clear_graphs()

                step_tokens = [generated[-1]] + draft
                g = get_graph(step_width)

                if is_greedy and g is not None:
                    preds = g.replay_greedy(model, step_tokens, kv_cache, dtype)
                    if draft:
                        spec_steps += 1
                        spec_proposed += len(draft)
                        new_toks, matched = verify_draft_greedy_ids(preds, draft)
                        spec_accepted += matched
                        kv_cache.advance(1 + matched)
                    else:
                        new_toks = [preds[0]]
                        kv_cache.advance(1)
                else:
                    step_logits = (
                        g.replay_logits(model, step_tokens, kv_cache, dtype)
                        if g is not None
                        else forward_step_eager(step_tokens)
                    )
                    if draft:
                        spec_steps += 1
                        spec_proposed += len(draft)
                        if is_greedy:
                            new_toks, matched = verify_draft_greedy(step_logits, draft)
                        else:
                            new_toks, matched = verify_draft_sampled(
                                step_logits,
                                draft,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                generator=generator,
                            )
                        spec_accepted += matched
                        kv_cache.advance(1 + matched)
                    else:
                        tok = _sample_single(step_logits[0, 0], temperature, top_p, top_k, generator)
                        new_toks = [tok]
                        kv_cache.advance(1)

                # Truncate at EOS or budget limit.
                hit_eos = False
                accepted_emit: list[int] = []
                for t in new_toks:
                    if len(generated) + len(accepted_emit) >= effective_max_new:
                        break
                    accepted_emit.append(t)
                    if t == eos_id:
                        hit_eos = True
                        break

                generated.extend(accepted_emit)
                drafter.observe(accepted_emit)
                pbar_pending += len(accepted_emit)
                if pbar_pending >= _PBAR_BATCH_TOKENS:
                    pbar.update(pbar_pending)
                    pbar_pending = 0
                    if progress_callback is not None:
                        progress_callback(len(generated), effective_max_new)

                if hit_eos:
                    stopped_reason = "eos"
                    break

                if stop_on_svg_close:
                    check_now = close_angle_ids is None or any(t in close_angle_ids for t in accepted_emit)
                    if check_now:
                        tail_str = tokenizer.decode(generated[-8:], skip_special_tokens=False)
                        if "</svg>" in tail_str:
                            stopped_reason = "svg_close"
                            break

                if watchdog.update(accepted_emit):
                    stopped_reason = "anti_loop"
                    break
    finally:
        if pbar_pending > 0:
            pbar.update(pbar_pending)
            if progress_callback is not None:
                progress_callback(len(generated), effective_max_new)
        clear_graphs()

    if is_cuda:
        torch.cuda.synchronize(device)
    t_decode = time.perf_counter() - t_dec0
    t_total = time.perf_counter() - t_start

    raw_text = tokenizer.decode(generated, skip_special_tokens=False)
    if raw_text.endswith(DEFAULT_STOP_STR):
        raw_text = raw_text[: -len(DEFAULT_STOP_STR)]
    raw_text = raw_text.strip()

    tok_s = len(generated) / max(t_decode, 1e-6)
    stats = GenerationStats(
        prompt_tokens=prompt_len,
        generated_tokens=len(generated),
        elapsed_seconds=t_total,
        prefill_seconds=t_prefill,
        decode_seconds=t_decode,
        tokens_per_second=tok_s,
        speculative_steps=spec_steps,
        speculative_proposed=spec_proposed,
        speculative_accepted=spec_accepted,
        stopped_reason=stopped_reason,
        kv_dtype=kv_cache.kv_dtype,
        used_cuda_graph=used_cuda_graph_any,
    )
    return raw_text, stats
