"""Lossless SVG-tailored speculative decoding (suffix lookup + XML tag/attribute trie).

Zero extra draft model, 100% mathematically lossless for greedy decoding and exact
rejection sampling for stochastic decoding. Exploits the extreme structural repetition
in long-horizon SVG code (<path d="M, fill="#, stroke-width=", </g>, repeated motifs).
"""

from __future__ import annotations

from collections import deque
import re
from typing import Optional

import torch

from .kv_cache import MAX_SPEC_ROWS


# High-probability SVG XML continuations used as cold-start drafts before n-grams repeat.
_SVG_SYNTAX_CONTINUATIONS: dict[str, tuple[str, ...]] = {
    "<path": (' d="M', ' fill="', ' stroke="'),
    "<rect": (' x="', ' width="'),
    "<circle": (' cx="', ' r="'),
    "<ellipse": (' cx="',),
    "<line": (' x1="',),
    "<polygon": (' points="',),
    "<polyline": (' points="',),
    "<text": (' x="', ' font-family="'),
    "<g": (' id="', ' transform="', ' fill="', ' opacity="'),
    "<linearGradient": (' id="', ' x1="'),
    "<radialGradient": (' id="', ' cx="'),
    "<stop": (' offset="', ' stop-color="#'),
    "stroke-": ('width="', 'linecap="', 'linejoin="', 'opacity="'),
    "fill-": ('opacity="', 'rule="'),
    "font-": ('size="', 'family="', 'weight="'),
    "stop-": ('color="#', 'opacity="'),
    "/>": ('\n  <path d="M', '\n  <rect x="', '\n</g>'),
}

_OPEN_TAG_RE = re.compile(r"<([a-zA-Z][\w:-]*)(?:\s[^>]*)?(?<!/)>")
_CLOSE_TAG_RE = re.compile(r"</([a-zA-Z][\w:-]*)\s*>")


class SVGDrafter:
    """Fast O(1)-amortized draft proposer combining rolling n-gram suffix lookup and SVG syntax hints."""

    def __init__(
        self,
        tokenizer=None,
        mode: str = "auto_svg_ngram_trie",
        max_draft: int = 6,
        max_ngram: int = 5,
        min_ngram: int = 2,
    ):
        self.tokenizer = tokenizer
        self.mode = mode
        self.max_draft = min(max_draft, MAX_SPEC_ROWS - 1)
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram

        # Map n-gram tuple -> most recent index right after that n-gram in `history`.
        self._ngram_pos: dict[tuple[int, ...], int] = {}
        self.history: list[int] = []
        self._syntax_token_cache: dict[str, list[int]] = {}
        self._text_tail: str = ""
        self._open_tags: list[str] = []

        if tokenizer is not None and mode == "auto_svg_ngram_trie":
            for trigger, continuations in _SVG_SYNTAX_CONTINUATIONS.items():
                for cont in continuations:
                    if cont not in self._syntax_token_cache:
                        ids = tokenizer.encode(cont, add_special_tokens=False)
                        if ids:
                            self._syntax_token_cache[cont] = list(ids[: self.max_draft])

    def reset(self) -> None:
        self._ngram_pos.clear()
        self.history.clear()
        self._text_tail = ""
        self._open_tags.clear()

    def observe(self, token_ids: list[int]) -> None:
        """Record newly committed tokens into the rolling suffix lookup table."""
        start = len(self.history)
        self.history.extend(token_ids)
        end = len(self.history)

        # Index all n-grams ending at each newly added position.
        for pos in range(max(self.min_ngram, start + 1), end + 1):
            for n in range(self.min_ngram, min(self.max_ngram, pos) + 1):
                key = tuple(self.history[pos - n : pos])
                self._ngram_pos[key] = pos

        if self.mode == "auto_svg_ngram_trie" and self.tokenizer is not None and token_ids:
            chunk = self.tokenizer.decode(token_ids, skip_special_tokens=False)
            self._text_tail = (self._text_tail + chunk)[-96:]
            for m in _OPEN_TAG_RE.finditer(chunk):
                self._open_tags.append(m.group(1))
                if len(self._open_tags) > 64:
                    self._open_tags.pop(0)
            for m in _CLOSE_TAG_RE.finditer(chunk):
                tag = m.group(1)
                if self._open_tags and self._open_tags[-1] == tag:
                    self._open_tags.pop()

    def propose(self, max_len: Optional[int] = None) -> list[int]:
        """Propose up to `max_len` draft tokens (strictly without mutating model state)."""
        if self.mode == "off":
            return []
        limit = min(self.max_draft, max_len) if max_len is not None else self.max_draft
        if limit <= 0:
            return []

        hist_len = len(self.history)
        # 1) Longest-match rolling suffix lookup (highest acceptance rate on repeating SVG structures).
        for n in range(min(self.max_ngram, hist_len), self.min_ngram - 1, -1):
            key = tuple(self.history[hist_len - n : hist_len])
            # Look up a *previous* occurrence (pos < hist_len) that has continuation tokens after it.
            prev_pos = self._find_previous_occurrence(key, hist_len)
            if prev_pos is not None and prev_pos < hist_len:
                draft = self.history[prev_pos : min(prev_pos + limit, hist_len)]
                if draft:
                    return draft

        # 2) Cold-start SVG XML tag-stack & attribute trie.
        if self.mode == "auto_svg_ngram_trie" and self.tokenizer is not None and self._text_tail:
            if self._text_tail.endswith("</") and self._open_tags:
                closing = f"{self._open_tags[-1]}>"
                ids = self.tokenizer.encode(closing, add_special_tokens=False)
                if ids:
                    return list(ids[:limit])
            for trigger, continuations in _SVG_SYNTAX_CONTINUATIONS.items():
                if self._text_tail.endswith(trigger):
                    ids = self._syntax_token_cache.get(continuations[0])
                    if ids:
                        return list(ids[:limit])
        return []

    def _find_previous_occurrence(self, key: tuple[int, ...], current_end: int) -> Optional[int]:
        pos = self._ngram_pos.get(key)
        if pos is not None and pos < current_end:
            return pos
        # Backward scan over a bounded recent window (last 1024 tokens) if the latest entry equals current_end.
        n = len(key)
        window_start = max(0, current_end - 1024)
        first = key[0]
        hist = self.history
        for i in range(current_end - n - 1, window_start - 1, -1):
            if hist[i] == first and tuple(hist[i : i + n]) == key:
                return i + n
        return None


class LoopWatchdog:
    """Detects degenerate repeating token loops common on natural photos at low temperature."""

    def __init__(self, enabled: bool = True, min_period: int = 8, max_period: int = 128, min_repeats: int = 6):
        self.enabled = enabled
        self.min_period = min_period
        self.max_period = max_period
        self.min_repeats = min_repeats
        self._buf: deque[int] = deque(maxlen=max_period * (min_repeats + 1))

    def reset(self) -> None:
        self._buf.clear()

    def update(self, token_ids: list[int]) -> bool:
        """Append tokens and return True if a stuck periodic loop is detected."""
        if not self.enabled:
            return False
        self._buf.extend(token_ids)
        n = len(self._buf)
        if n < self.min_period * self.min_repeats:
            return False
        seq = list(self._buf)
        for p in range(self.min_period, min(self.max_period, n // self.min_repeats) + 1):
            unit = seq[n - p : n]
            ok = True
            for r in range(2, self.min_repeats + 1):
                if seq[n - r * p : n - (r - 1) * p] != unit:
                    ok = False
                    break
            if ok:
                return True
        return False


def verify_draft_greedy(
    logits: torch.Tensor,
    draft_ids: list[int],
) -> tuple[list[int], int]:
    """Lossless greedy verification of `draft_ids` against target `logits [1, K+1, V]`.

    `logits[0, i]` predicts the token following `input_row[i]` (where row 0 is the last
    committed token and rows 1..K are the K draft tokens).

    Returns `(accepted_tokens, num_draft_accepted)`. Always emits at least 1 token
    (the exact greedy token for row 0) and up to `K + 1` tokens if all K drafts match.
    """
    preds = torch.argmax(logits[0], dim=-1).tolist()
    accepted: list[int] = []
    matched = 0
    for i, d_tok in enumerate(draft_ids):
        target_tok = preds[i]
        accepted.append(target_tok)
        if target_tok == d_tok:
            matched += 1
        else:
            return accepted, matched
    # All K draft tokens matched: also emit the bonus (K+1)-th token from the final row!
    accepted.append(preds[len(draft_ids)])
    return accepted, matched


def verify_draft_sampled(
    logits: torch.Tensor,
    draft_ids: list[int],
    temperature: float,
    top_p: float,
    top_k: int,
    generator: torch.Generator,
) -> tuple[list[int], int]:
    """Lossless stochastic verification (exact greedy-drafter rejection sampling).

    Since our SVG drafter proposes deterministic candidates `d_i` (q(d_i)=1), accepting
    `d_i` with probability `p(d_i)` and otherwise sampling from `normalize(max(0, p - e_{d_i}))`
    reproduces the exact target distribution `p`!
    """
    if temperature <= 0.0:
        return verify_draft_greedy(logits, draft_ids)

    scaled = logits[0].float() / max(temperature, 1e-5)
    probs = _filter_probs(scaled, top_p=top_p, top_k=top_k)  # [K+1, V]
    accepted: list[int] = []
    matched = 0
    u_vals = torch.rand((len(draft_ids),), generator=generator, device=probs.device)

    for i, d_tok in enumerate(draft_ids):
        p_row = probs[i]
        p_draft = p_row[d_tok]
        if float(u_vals[i].item()) < float(p_draft.item()):
            accepted.append(d_tok)
            matched += 1
        else:
            # Residual distribution: zero out rejected draft token and renormalize.
            resid = p_row.clone()
            resid[d_tok] = 0.0
            total = resid.sum()
            if float(total.item()) > 1e-8:
                resid = resid / total
                tok = int(torch.multinomial(resid, num_samples=1, generator=generator).item())
            else:
                tok = d_tok
            accepted.append(tok)
            return accepted, matched

    bonus = int(torch.multinomial(probs[len(draft_ids)], num_samples=1, generator=generator).item())
    accepted.append(bonus)
    return accepted, matched


def _filter_probs(logits: torch.Tensor, top_p: float = 1.0, top_k: int = 0) -> torch.Tensor:
    if top_k > 0 and top_k < logits.shape[-1]:
        vals, _ = torch.topk(logits, top_k, dim=-1)
        thresh = vals[..., -1:].expand_as(logits)
        logits = logits.masked_fill(logits < thresh, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum >= top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        mask = torch.zeros_like(remove).scatter(-1, sorted_idx, remove)
        logits = logits.masked_fill(mask, float("-inf"))
    return torch.softmax(logits, dim=-1)
