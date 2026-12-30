"""Bottom-up PMI-guided vocabulary learning for minimum-piece / min-cost segmentation."""

from __future__ import annotations

import math
from collections import Counter

from atom_tokenizer.algorithms.base import BaseTrainerAlgorithm
from atom_tokenizer.algorithms.unigram_mdl import _viterbi_segment_counts
from atom_tokenizer.config import TrainerConfig
from atom_tokenizer.segmentation.native import NativeTrie, is_native_available
from atom_tokenizer.segmentation.trie import ByteTrie
from atom_tokenizer.vocabulary import Vocabulary


class PMIMinPieceAlgorithm(BaseTrainerAlgorithm):
    """Bottom-up Pointwise Mutual Information + frequency piece discovery.

    Unlike BPE, learned pieces are not locked to a greedy merge tree at
    inference time: the resulting vocabulary is segmented via exact
    minimum-cost / minimum-piece dynamic programming over a prefix trie.
    """

    name = "pmi_minpiece"

    def train(self, chunk_counts: dict[bytes, int], config: TrainerConfig) -> Vocabulary:
        special_tokens = list(dict.fromkeys(config.special_tokens))
        target_learned = config.vocab_size - 256 - len(special_tokens)

        weighted_chunks = sorted(chunk_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(weighted_chunks) > config.max_unique_chunks:
            weighted_chunks = weighted_chunks[: config.max_unique_chunks]

        # Represent each unique chunk as a mutable list of byte pieces
        seqs: list[tuple[list[bytes], int]] = [
            ([bytes([b]) for b in chunk], weight) for chunk, weight in weighted_chunks if chunk
        ]

        learned_pieces: list[bytes] = []
        seen_pieces: set[bytes] = {bytes([b]) for b in range(256)}
        max_len = config.max_piece_length
        min_freq = max(1, config.min_frequency)
        beta = config.pmi_beta

        while len(learned_pieces) < target_learned:
            unigrams: Counter[bytes] = Counter()
            bigrams: Counter[tuple[bytes, bytes]] = Counter()
            total_tokens = 0

            for seq, weight in seqs:
                n = len(seq)
                total_tokens += n * weight
                for idx, tok in enumerate(seq):
                    unigrams[tok] += weight
                    if idx + 1 < n:
                        bigrams[(tok, seq[idx + 1])] += weight

            if total_tokens == 0 or not bigrams:
                break

            if len(bigrams) > config.max_pmi_bigrams:
                top_bg = sorted(bigrams.items(), key=lambda kv: (-kv[1], kv[0]))[: config.max_pmi_bigrams]
                bigrams = Counter(dict(top_bg))

            scored: list[tuple[float, int, bytes, tuple[bytes, bytes]]] = []
            log_total = math.log(total_tokens)
            for (p1, p2), cnt in bigrams.items():
                if cnt < min_freq:
                    continue
                merged = p1 + p2
                if len(merged) > max_len or merged in seen_pieces:
                    continue
                # log(P(p1, p2) / (P(p1) * P(p2))) = log(cnt) + log(total) - log(u1) - log(u2)
                pmi = max(0.0, math.log(cnt) + log_total - math.log(unigrams[p1]) - math.log(unigrams[p2]))
                score = float(cnt) * ((pmi + 1e-6) ** beta)
                scored.append((score, cnt, merged, (p1, p2)))

            if not scored:
                break

            scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            budget = min(config.pmi_batch_merges, target_learned - len(learned_pieces))
            if budget <= 0:
                break

            selected_pairs: dict[tuple[bytes, bytes], bytes] = {}
            for _, _, merged, pair in scored:
                if merged in seen_pieces:
                    continue
                seen_pieces.add(merged)
                learned_pieces.append(merged)
                selected_pairs[pair] = merged
                if len(selected_pairs) >= budget:
                    break

            if not selected_pairs:
                break

            # Apply selected merges to sequences for the next discovery round
            new_seqs: list[tuple[list[bytes], int]] = []
            for seq, weight in seqs:
                if len(seq) < 2:
                    new_seqs.append((seq, weight))
                    continue
                merged_seq: list[bytes] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n:
                        rep = selected_pairs.get((seq[i], seq[i + 1]))
                        if rep is not None:
                            merged_seq.append(rep)
                            i += 2
                            continue
                    merged_seq.append(seq[i])
                    i += 1
                new_seqs.append((merged_seq, weight))
            seqs = new_seqs

        # Build final vocabulary and calibrate costs via DP segmentation
        vocab = Vocabulary(
            special_tokens=special_tokens,
            fallback_cost=config.segmentation.fallback_cost,
        )
        for p in sorted(learned_pieces):
            vocab.add_piece(p, 1.0)

        trie = ByteTrie()
        ntrie = NativeTrie(max(2048, vocab.vocab_size * 2)) if is_native_available() else None
        for tid, piece, _ in vocab.iter_pieces():
            # Initial min-piece cost (slightly prefer learned over fallback)
            init_cost = 1.0 + 1e-4 if len(piece) == 1 else 1.0
            vocab.update_cost(tid, init_cost)
            trie.insert(piece, tid, init_cost)
            if ntrie is not None:
                ntrie.insert(piece, tid, init_cost)

        counts = (
            ntrie.viterbi_counts(weighted_chunks, vocab.vocab_size)
            if ntrie is not None
            else _viterbi_segment_counts(weighted_chunks, trie, vocab.vocab_size)
        )
        if config.segmentation.objective == "probabilistic":
            smoothing = 1e-3
            total = sum(counts[vocab.byte_offset :]) + smoothing * (vocab.vocab_size - vocab.byte_offset)
            if total <= 0.0:
                total = 1.0
            for tid, piece, _ in vocab.iter_pieces():
                c = counts[tid]
                if len(piece) == 1 and c <= 0.0:
                    cost = config.segmentation.fallback_cost
                elif c <= 0.0 and total <= smoothing * (vocab.vocab_size - vocab.byte_offset):
                    cost = config.segmentation.fallback_cost
                else:
                    cost = -math.log((c + smoothing) / total)
                vocab.update_cost(tid, cost)
        else:
            for tid, piece, _ in vocab.iter_pieces():
                if len(piece) == 1 and counts[tid] <= 0.0:
                    vocab.update_cost(tid, 1.0 + 1e-4)
                else:
                    vocab.update_cost(tid, 1.0)

        return vocab
