"""Compression, coverage, throughput, and memory evaluation metrics."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from atom_tokenizer.evaluation.baselines import TokenizerAdapter


@dataclass(slots=True)
class CompressionMetrics:
    total_documents: int
    total_tokens: int
    total_chars: int
    total_bytes: int
    tokens_per_char: float
    tokens_per_byte: float
    avg_sequence_length: float
    compression_ratio_bytes_per_token: float


@dataclass(slots=True)
class CoverageMetrics:
    roundtrip_exact_rate: float
    unk_rate: float
    multilingual_tokens_per_char: dict[str, float]
    rare_word_tokens_per_word: float


@dataclass(slots=True)
class PerformanceMetrics:
    train_time_sec: float
    encode_chars_per_sec: float
    encode_bytes_per_sec: float
    decode_tokens_per_sec: float
    peak_encode_memory_mb: float


@dataclass(slots=True)
class EvaluationReport:
    name: str
    vocab_size: int
    compression: CompressionMetrics
    coverage: CoverageMetrics
    performance: PerformanceMetrics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_MULTILINGUAL_PROBES: dict[str, str] = {
    "english": "The quick brown fox jumps over the lazy dog in the quiet valley.",
    "french": "Les modèles de langage modernes nécessitent une tokenisation efficace.",
    "arabic": "تتطلب النماذج اللغوية الحديثة تقسيما دقيقا للنصوص العربية.",
    "japanese": "現代の言語モデルは効率的なトークン化を必要としています。",
    "cyrillic": "Современные языковые модели требуют эффективной токенизации текста.",
    "code": "def quicksort(arr):\n    return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x < arr[0]])",
    "math": "Compute 12345 * 67890 + 3.14159265 = 838102053.14159265 for x >= 0.",
}

DEFAULT_RARE_WORDS: list[str] = [
    "antidisestablishmentarianism",
    "pneumonoultramicroscopicsilicovolcanoconiosis",
    "electroencephalographically",
    "incomprehensibilities",
    "counterrevolutionaries",
    "hypercholesterolemia",
    "unconstitutionality",
    "microspectrophotometry",
]


def evaluate_tokenizer(
    adapter: TokenizerAdapter,
    eval_docs: Sequence[str],
    *,
    train_time_sec: float = 0.0,
    multilingual_probes: dict[str, str] | None = None,
    rare_words: Sequence[str] | None = None,
) -> EvaluationReport:
    """Run compression, coverage, throughput, and memory benchmarks on ``adapter``."""
    probes = multilingual_probes or DEFAULT_MULTILINGUAL_PROBES
    rares = rare_words or DEFAULT_RARE_WORDS

    total_docs = len(eval_docs)
    total_chars = sum(len(d) for d in eval_docs)
    total_bytes = sum(len(d.encode("utf-8")) for d in eval_docs)

    # Warmup pass
    if eval_docs:
        _ = adapter.encode(eval_docs[0])

    # Pure encode timing (no tracemalloc overhead)
    t0 = time.perf_counter()
    encoded_docs = [adapter.encode(d) for d in eval_docs]
    encode_elapsed = max(time.perf_counter() - t0, 1e-9)

    total_tokens = sum(len(ids) for ids in encoded_docs)

    # Pure decode timing
    t1 = time.perf_counter()
    decoded_docs = [adapter.decode(ids) for ids in encoded_docs]
    decode_elapsed = max(time.perf_counter() - t1, 1e-9)

    # Separate peak memory measurement
    tracemalloc.start()
    _ = [adapter.encode(d) for d in eval_docs]
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    exact_matches = sum(1 for orig, dec in zip(eval_docs, decoded_docs) if orig == dec)
    unk_id = adapter.unk_token_id
    unk_count = (
        sum(ids.count(unk_id) for ids in encoded_docs) if unk_id is not None else 0
    )

    ml_fertility: dict[str, float] = {}
    for lang, sample in probes.items():
        ids = adapter.encode(sample)
        ml_fertility[lang] = len(ids) / max(len(sample), 1)

    rare_tok_total = sum(len(adapter.encode(w)) for w in rares)
    rare_tpw = rare_tok_total / max(len(rares), 1)

    compression = CompressionMetrics(
        total_documents=total_docs,
        total_tokens=total_tokens,
        total_chars=total_chars,
        total_bytes=total_bytes,
        tokens_per_char=total_tokens / max(total_chars, 1),
        tokens_per_byte=total_tokens / max(total_bytes, 1),
        avg_sequence_length=total_tokens / max(total_docs, 1),
        compression_ratio_bytes_per_token=total_bytes / max(total_tokens, 1),
    )
    coverage = CoverageMetrics(
        roundtrip_exact_rate=exact_matches / max(total_docs, 1),
        unk_rate=unk_count / max(total_tokens, 1),
        multilingual_tokens_per_char=ml_fertility,
        rare_word_tokens_per_word=rare_tpw,
    )
    performance = PerformanceMetrics(
        train_time_sec=train_time_sec,
        encode_chars_per_sec=total_chars / encode_elapsed,
        encode_bytes_per_sec=total_bytes / encode_elapsed,
        decode_tokens_per_sec=total_tokens / decode_elapsed,
        peak_encode_memory_mb=peak_bytes / (1024.0 * 1024.0),
    )
    return EvaluationReport(
        name=adapter.name,
        vocab_size=adapter.vocab_size,
        compression=compression,
        coverage=coverage,
        performance=performance,
    )
