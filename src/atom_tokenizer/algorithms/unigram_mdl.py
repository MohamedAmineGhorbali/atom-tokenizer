"""Top-down Unigram-MDL vocabulary learning algorithm."""

from __future__ import annotations

import math
from collections import Counter

from atom_tokenizer.algorithms.base import BaseTrainerAlgorithm
from atom_tokenizer.config import TrainerConfig
from atom_tokenizer.segmentation.native import NativeTrie, is_native_available
from atom_tokenizer.segmentation.trie import ByteTrie
from atom_tokenizer.vocabulary import Vocabulary

_INF = float("inf")
_REL_TIE_EPS = 1e-9


def _viterbi_segment_counts(
    chunk_counts: list[tuple[bytes, int]],
    trie: ByteTrie,
    num_tokens: int,
) -> list[float]:
    """Run Viterbi DP over weighted chunks and return expected token counts."""
    counts = [0.0] * num_tokens
    children = trie.children
    token_ids = trie.token_ids
    costs = trie.costs
    max_len = trie.max_len

    for data, weight in chunk_counts:
        n = len(data)
        if n == 0:
            continue
        dp = [_INF] * (n + 1)
        dp[n] = 0.0
        next_end = [0] * n
        next_tid = [-1] * n

        for i in range(n - 1, -1, -1):
            node = 0
            limit = min(n, i + max_len)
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
                        if cand < best_cost - tol or (
                            abs(cand - best_cost) <= tol and j > best_end
                        ):
                            best_cost = cand
                            best_end = j
                            best_tid = tid

            dp[i] = best_cost
            next_end[i] = best_end
            next_tid[i] = best_tid

        i = 0
        while i < n:
            counts[next_tid[i]] += weight
            i = next_end[i]

    return counts


def _alternative_cost(piece: bytes, own_tid: int, trie: ByteTrie) -> float:
    """Compute best segmentation cost of ``piece`` without using ``own_tid``."""
    n = len(piece)
    dp = [_INF] * (n + 1)
    dp[n] = 0.0
    children = trie.children
    token_ids = trie.token_ids
    costs = trie.costs
    max_len = trie.max_len

    for i in range(n - 1, -1, -1):
        node = 0
        limit = min(n, i + max_len)
        best = _INF
        for pos in range(i, limit):
            nxt = children[node].get(piece[pos])
            if nxt is None:
                break
            node = nxt
            tid = token_ids[node]
            if tid != -1 and tid != own_tid:
                cand = costs[node] + dp[pos + 1]
                if cand < best:
                    best = cand
        dp[i] = best
    return dp[0]


class UnigramMDLAlgorithm(BaseTrainerAlgorithm):
    """Top-down Expectation-Maximization + MDL pruning vocabulary learner."""

    name = "unigram_mdl"

    def _mine_seed_pieces(
        self,
        weighted_chunks: list[tuple[bytes, int]],
        target_learned: int,
        config: TrainerConfig,
    ) -> list[bytes]:
        """Mine frequent multi-byte substrings with bounded streaming heavy-hitter pruning."""
        substr_counts: Counter[bytes] = Counter()
        max_len = config.max_piece_length
        seed_limit = max(target_learned * config.seed_vocab_multiplier, target_learned)
        high_water = max(seed_limit * 8, 250_000)

        for chunk, weight in weighted_chunks:
            n = len(chunk)
            if n < 2:
                continue
            limit_len = min(n, max_len)
            for i in range(n):
                end_limit = min(n, i + limit_len)
                for j in range(i + 2, end_limit + 1):
                    substr_counts[chunk[i:j]] += weight

            if len(substr_counts) > high_water:
                # Retain top heavy-hitters to keep memory bounded on large corpora
                top_items = sorted(
                    substr_counts.items(),
                    key=lambda kv: (-kv[1] * len(kv[0]), -kv[1], kv[0]),
                )[: seed_limit * 4]
                substr_counts = Counter(dict(top_items))

        min_freq = max(1, config.min_frequency)
        candidates = [
            (cnt * len(piece), cnt, piece)
            for piece, cnt in substr_counts.items()
            if cnt >= min_freq
        ]
        # Deterministic sort: highest score, then highest count, then lexicographic
        candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return [piece for _, _, piece in candidates[:seed_limit]]

    def train(self, chunk_counts: dict[bytes, int], config: TrainerConfig) -> Vocabulary:
        special_tokens = list(dict.fromkeys(config.special_tokens))
        target_learned = config.vocab_size - 256 - len(special_tokens)

        # Deterministic ordering of chunks
        weighted_chunks = sorted(chunk_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(weighted_chunks) > config.max_unique_chunks:
            weighted_chunks = weighted_chunks[: config.max_unique_chunks]

        seed_pieces = self._mine_seed_pieces(weighted_chunks, target_learned, config)
        active_pieces: list[bytes] = list(seed_pieces)

        # Initial uniform-like costs (shorter pieces slightly cheaper to start)
        piece_costs: dict[bytes, float] = {p: 5.0 + 0.5 * len(p) for p in active_pieces}
        byte_costs: list[float] = [config.segmentation.fallback_cost] * 256
        for chunk, weight in weighted_chunks:
            for b in chunk:
                byte_costs[b] = min(byte_costs[b], 10.0)

        smoothing = 1e-3

        def build_temp_vocab_and_trie(pieces: list[bytes]) -> tuple[Vocabulary, ByteTrie, NativeTrie | None]:
            vocab = Vocabulary(
                special_tokens=special_tokens,
                fallback_cost=config.segmentation.fallback_cost,
            )
            for b in range(256):
                vocab.update_cost(vocab.byte_offset + b, byte_costs[b])
            for p in pieces:
                vocab.add_piece(p, piece_costs.get(p, 8.0))
            trie = ByteTrie()
            ntrie = NativeTrie(max(2048, vocab.vocab_size * 2)) if is_native_available() else None
            for tid, piece, cost in vocab.iter_pieces():
                trie.insert(piece, tid, cost)
                if ntrie is not None:
                    ntrie.insert(piece, tid, cost)
            return vocab, trie, ntrie

        # Top-down EM + MDL pruning loop
        while len(active_pieces) > target_learned:
            vocab, trie, ntrie = build_temp_vocab_and_trie(active_pieces)
            for _ in range(2):
                counts = (
                    ntrie.viterbi_counts(weighted_chunks, vocab.vocab_size)
                    if ntrie is not None
                    else _viterbi_segment_counts(weighted_chunks, trie, vocab.vocab_size)
                )
                total = sum(counts[vocab.byte_offset :]) + smoothing * (vocab.vocab_size - vocab.byte_offset)
                if total <= 0.0:
                    total = 1.0
                for b in range(256):
                    tid = vocab.byte_offset + b
                    c = counts[tid]
                    if c > 0:
                        byte_costs[b] = -math.log((c + smoothing) / total)
                    else:
                        byte_costs[b] = config.segmentation.fallback_cost
                    vocab.update_cost(tid, byte_costs[b])
                    pb = bytes([b])
                    trie.insert(pb, tid, byte_costs[b])
                    if ntrie is not None:
                        ntrie.insert(pb, tid, byte_costs[b])

                for p in active_pieces:
                    tid = vocab.get_piece_id(p)
                    assert tid is not None
                    c = counts[tid]
                    new_cost = -math.log((c + smoothing) / total)
                    piece_costs[p] = new_cost
                    vocab.update_cost(tid, new_cost)
                    trie.insert(p, tid, new_cost)
                    if ntrie is not None:
                        ntrie.insert(p, tid, new_cost)

            # Compute MDL-penalized likelihood loss for each active multi-byte piece
            scored: list[tuple[float, bytes]] = []
            for p in active_pieces:
                tid = vocab.get_piece_id(p)
                assert tid is not None
                usage = counts[tid]
                if usage <= 0.0:
                    utility = -config.mdl_length_penalty * len(p)
                else:
                    alt = _alternative_cost(p, tid, trie)
                    delta_ll = usage * max(0.0, alt - piece_costs[p])
                    utility = delta_ll - config.mdl_length_penalty * len(p)
                scored.append((utility, p))

            # Deterministic sort: lowest utility first (pruned first)
            scored.sort(key=lambda x: (x[0], x[1]))
            excess = len(active_pieces) - target_learned
            n_prune = min(excess, max(1, int(len(active_pieces) * config.prune_fraction)))
            active_pieces = [p for _, p in scored[n_prune:]]

        # Final EM calibration on surviving vocabulary
        active_pieces.sort()
        vocab, trie, ntrie = build_temp_vocab_and_trie(active_pieces)
        final_counts: list[float] = [0.0] * vocab.vocab_size
        for _ in range(max(1, config.num_iterations)):
            final_counts = (
                ntrie.viterbi_counts(weighted_chunks, vocab.vocab_size)
                if ntrie is not None
                else _viterbi_segment_counts(weighted_chunks, trie, vocab.vocab_size)
            )
            total = sum(final_counts[vocab.byte_offset :]) + smoothing * (vocab.vocab_size - vocab.byte_offset)
            if total <= 0.0:
                total = 1.0
            for tid, piece, _ in vocab.iter_pieces():
                c = final_counts[tid]
                if len(piece) == 1 and c <= 0.0:
                    cost = config.segmentation.fallback_cost
                elif c <= 0.0 and total <= smoothing * (vocab.vocab_size - vocab.byte_offset):
                    cost = config.segmentation.fallback_cost
                else:
                    cost = -math.log((c + smoothing) / total)
                vocab.update_cost(tid, cost)
                trie.insert(piece, tid, cost)
                if ntrie is not None:
                    ntrie.insert(piece, tid, cost)

        # If min_piece objective is requested, assign uniform piece costs
        if config.segmentation.objective == "min_piece":
            for tid, piece, _ in vocab.iter_pieces():
                if len(piece) == 1 and final_counts[tid] <= 0.0:
                    vocab.update_cost(tid, 1.0 + 1e-4)
                else:
                    vocab.update_cost(tid, 1.0)

        return vocab
