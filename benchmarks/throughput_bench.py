"""Reproducible throughput and memory benchmark for ATOM Tokenizer."""

from __future__ import annotations

import statistics
import time
import tracemalloc

from atom_tokenizer import SegmentationConfig, Tokenizer, TrainerConfig
from atom_tokenizer.segmentation.native import is_native_available


DIVERSE_CORPUS = [
    "Once upon a time, a curious fox wandered through a misty pine forest at dawn.",
    "Tokenization is more than compression: subword boundaries shape transformer attention.",
    "def quicksort(arr: list[int]) -> list[int]:\n    return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x < arr[0]]) + [arr[0]] + quicksort([x for x in arr[1:] if x >= arr[0]])",
    "SELECT user_id, COUNT(*) AS n FROM events WHERE ts >= '2026-01-01' GROUP BY user_id;",
    "Arithmetic: (12345 * 67890) / 3.14159265 = 266776130.985; 2^16 = 65536.",
    "Multilingual: Les modèles de langage; مرحبا بالعالم; 日本語のテスト; Современные модели 🚀.",
]


def main() -> None:
    backend = "C11 native" if is_native_available() else "pure Python"
    print(f"Active DP backend: {backend}")

    train_corpus = DIVERSE_CORPUS * 100
    eval_payload = DIVERSE_CORPUS * 50
    total_bytes = sum(len(s.encode("utf-8")) for s in eval_payload)

    for algo, obj in [("unigram_mdl", "probabilistic"), ("pmi_minpiece", "min_piece")]:
        t0 = time.perf_counter()
        tok = Tokenizer.train_from_iterator(
            train_corpus,
            config=TrainerConfig(
                vocab_size=1000,
                algorithm=algo,  # type: ignore[arg-type]
                segmentation=SegmentationConfig(objective=obj),  # type: ignore[arg-type]
            ),
        )
        train_s = time.perf_counter() - t0

        # Warmup
        _ = tok.encode_batch(eval_payload[:6])

        # Timing passes without tracemalloc overhead
        enc_times: list[float] = []
        dec_times: list[float] = []
        encoded = []
        for _ in range(5):
            t1 = time.perf_counter()
            encoded = tok.encode_batch(eval_payload)
            enc_times.append(time.perf_counter() - t1)

            t2 = time.perf_counter()
            _ = tok.decode_batch(encoded)
            dec_times.append(time.perf_counter() - t2)

        enc_s = statistics.median(enc_times)
        dec_s = statistics.median(dec_times)
        total_toks = sum(len(x) for x in encoded)

        # Separate memory measurement
        tracemalloc.start()
        _ = tok.encode_batch(eval_payload)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        print(
            f"[{algo}/{obj}] train={train_s:.2f}s | "
            f"encode={total_bytes / enc_s / 1024:.1f} KB/s | "
            f"decode={total_toks / dec_s / 1e6:.2f} Mtok/s | "
            f"peak_py_alloc={peak / 1024 / 1024:.2f} MB"
        )


if __name__ == "__main__":
    main()
