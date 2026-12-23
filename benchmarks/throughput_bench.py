"""Reproducible throughput and memory benchmark for ATOM Tokenizer."""

from __future__ import annotations

import time
import tracemalloc

from atom_tokenizer import SegmentationConfig, Tokenizer, TrainerConfig


def main() -> None:
    corpus = [
        "The quick brown fox jumps over the lazy dog near the riverbank.",
        "Dynamic programming over a prefix trie enables exact minimum-cost segmentation.",
        "for i in range(100): total += compute_cost(tokens[i])",
    ] * 200

    for algo, obj in [("unigram_mdl", "probabilistic"), ("pmi_minpiece", "min_piece")]:
        t0 = time.perf_counter()
        tok = Tokenizer.train_from_iterator(
            corpus,
            config=TrainerConfig(
                vocab_size=1000,
                algorithm=algo,  # type: ignore[arg-type]
                segmentation=SegmentationConfig(objective=obj),  # type: ignore[arg-type]
            ),
        )
        train_s = time.perf_counter() - t0

        payload = corpus * 5
        total_bytes = sum(len(s.encode("utf-8")) for s in payload)

        tracemalloc.start()
        t1 = time.perf_counter()
        encoded = tok.encode_batch(payload)
        enc_s = time.perf_counter() - t1
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        t2 = time.perf_counter()
        _ = tok.decode_batch(encoded)
        dec_s = time.perf_counter() - t2
        total_toks = sum(len(x) for x in encoded)

        print(
            f"[{algo}/{obj}] train={train_s:.2f}s | "
            f"encode={total_bytes/enc_s/1024:.1f} KB/s | "
            f"decode={total_toks/dec_s/1e6:.2f} Mtok/s | "
            f"peak_mem={peak/1024/1024:.2f} MB"
        )


if __name__ == "__main__":
    main()
