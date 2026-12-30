"""Dynamic-programming minimum-cost segmentation and FFBS subword sampling."""

from __future__ import annotations

import math
import random

from atom_tokenizer.config import SegmentationConfig
from atom_tokenizer.segmentation.native import NativeTrie, is_native_available
from atom_tokenizer.segmentation.trie import ByteTrie
from atom_tokenizer.vocabulary import Vocabulary

_INF = float("inf")
_REL_TIE_EPS = 1e-9


def _logsumexp(values: list[float]) -> float:
    if not values:
        return -_INF
    m = max(values)
    if m == -_INF:
        return -_INF
    return m + math.log(sum(math.exp(v - m) for v in values))


class SegmentationEngine:
    """Trie-accelerated dynamic-programming segmentation engine.

    Supports:
        1. Minimum-cost deterministic segmentation (Viterbi / shortest path):
               L(x) = min sum_i cost(t_i)
           with deterministic tie-breaking (longest_first or shortest_first).
        2. Stochastic subword regularization via Backward-logsumexp + Forward
           sampling (FFBS) over the exact DP lattice.
    """

    def __init__(self, vocabulary: Vocabulary, config: SegmentationConfig | None = None, *, use_native: bool = True) -> None:
        self.vocabulary = vocabulary
        self.config = config or SegmentationConfig()
        self.trie = ByteTrie()
        self._native_trie: NativeTrie | None = (
            NativeTrie(max(2048, vocabulary.vocab_size * 2))
            if (use_native and is_native_available())
            else None
        )
        self._build_trie()

    def _build_trie(self) -> None:
        for tid, piece, cost in self.vocabulary.iter_pieces():
            self.trie.insert(piece, tid, cost)
            if self._native_trie is not None:
                self._native_trie.insert(piece, tid, cost)

    def rebuild(self) -> None:
        """Rebuild the prefix trie after vocabulary updates."""
        self.trie = ByteTrie()
        if self._native_trie is not None:
            self._native_trie = NativeTrie(max(2048, self.vocabulary.vocab_size * 2))
        self._build_trie()

    def segment_bytes(
        self,
        data: bytes,
        *,
        sample: bool | None = None,
        temperature: float | None = None,
        rng: random.Random | None = None,
    ) -> list[int]:
        """Segment a byte sequence into token IDs."""
        n = len(data)
        if n == 0:
            return []

        use_sample = self.config.sample if sample is None else sample
        if use_sample:
            temp = self.config.temperature if temperature is None else temperature
            return self._sample_ffbs(data, temp, rng or random.Random())

        return self._segment_min_cost(data)

    def segment_chunks(
        self,
        chunks: list[bytes],
        *,
        sample: bool | None = None,
        temperature: float | None = None,
        rng: random.Random | None = None,
    ) -> list[int]:
        """Segment multiple byte chunks, batching into one C call when deterministic."""
        if not chunks:
            return []
        use_sample = self.config.sample if sample is None else sample
        if not use_sample and self._native_trie is not None:
            longest = self.config.tie_breaking == "longest_first"
            if len(chunks) <= 8:
                out: list[int] = []
                seg = self._native_trie.segment
                for c in chunks:
                    out.extend(seg(c, longest))
                return out
            return self._native_trie.segment_chunks(chunks, longest_first=longest)
        out: list[int] = []
        for c in chunks:
            out.extend(self.segment_bytes(c, sample=sample, temperature=temperature, rng=rng))
        return out

    def _segment_min_cost(self, data: bytes) -> list[int]:
        """Backward DP minimizing sum of piece costs with deterministic tie-breaking."""
        if self._native_trie is not None:
            return self._native_trie.segment(
                data,
                longest_first=(self.config.tie_breaking == "longest_first"),
            )

        n = len(data)
        dp = [_INF] * (n + 1)
        dp[n] = 0.0
        next_end = [0] * n
        next_tid = [-1] * n

        children = self.trie.children
        token_ids = self.trie.token_ids
        costs = self.trie.costs
        max_len = self.trie.max_len
        longest_first = self.config.tie_breaking == "longest_first"

        for i in range(n - 1, -1, -1):
            node = 0
            limit = i + max_len
            if limit > n:
                limit = n
            best_cost = _INF
            best_end = i + 1
            best_tid = -1

            for pos in range(i, limit):
                nxt = children[node].get(data[pos])
                if nxt is None:
                    break
                node = nxt
                tid = token_ids[node]
                if tid != -1:
                    j = pos + 1
                    cand = costs[node] + dp[j]
                    if math.isinf(best_cost):
                        best_cost = cand
                        best_end = j
                        best_tid = tid
                    else:
                        tol = _REL_TIE_EPS * max(1.0, abs(best_cost))
                        if cand < best_cost - tol:
                            best_cost = cand
                            best_end = j
                            best_tid = tid
                        elif abs(cand - best_cost) <= tol:
                            if longest_first and j > best_end:
                                best_cost = cand
                                best_end = j
                                best_tid = tid
                            elif not longest_first and j < best_end:
                                best_cost = cand
                                best_end = j
                                best_tid = tid

            dp[i] = best_cost
            next_end[i] = best_end
            next_tid[i] = best_tid

        out: list[int] = []
        i = 0
        while i < n:
            out.append(next_tid[i])
            i = next_end[i]
        return out

    def _sample_ffbs(self, data: bytes, temperature: float, rng: random.Random) -> list[int]:
        """Forward-Filtering Backward-Sampling (implemented as backward-LSE + forward sample)."""
        n = len(data)
        alpha = 1.0 / max(temperature, 1e-6)
        log_beta = [-_INF] * (n + 1)
        log_beta[n] = 0.0

        children = self.trie.children
        token_ids = self.trie.token_ids
        costs = self.trie.costs
        max_len = self.trie.max_len

        for i in range(n - 1, -1, -1):
            node = 0
            limit = min(n, i + max_len)
            terms: list[float] = []
            for pos in range(i, limit):
                nxt = children[node].get(data[pos])
                if nxt is None:
                    break
                node = nxt
                tid = token_ids[node]
                if tid != -1:
                    j = pos + 1
                    if log_beta[j] > -_INF:
                        terms.append(-alpha * costs[node] + log_beta[j])
            log_beta[i] = _logsumexp(terms)

        out: list[int] = []
        i = 0
        while i < n:
            node = 0
            limit = min(n, i + max_len)
            cands: list[tuple[int, int, float]] = []
            for pos in range(i, limit):
                nxt = children[node].get(data[pos])
                if nxt is None:
                    break
                node = nxt
                tid = token_ids[node]
                if tid != -1:
                    j = pos + 1
                    if log_beta[j] > -_INF:
                        cands.append((j, tid, -alpha * costs[node] + log_beta[j]))

            max_w = max(w for _, _, w in cands)
            weights = [math.exp(w - max_w) for _, _, w in cands]
            total = sum(weights)
            r = rng.random() * total
            acc = 0.0
            chosen_j, chosen_tid = cands[-1][0], cands[-1][1]
            for (j, tid, _), w in zip(cands, weights):
                acc += w
                if r <= acc:
                    chosen_j, chosen_tid = j, tid
                    break
            out.append(chosen_tid)
            i = chosen_j
        return out
