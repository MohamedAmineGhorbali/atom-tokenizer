"""Evaluation framework for comparing ATOM against established tokenizer baselines."""

from atom_tokenizer.evaluation.baselines import (
    AtomTokenizerAdapter,
    HuggingFaceBPEAdapter,
    SentencePieceBPEAdapter,
    SentencePieceUnigramAdapter,
    TokenizerAdapter,
)
from atom_tokenizer.evaluation.metrics import (
    CompressionMetrics,
    CoverageMetrics,
    EvaluationReport,
    PerformanceMetrics,
    evaluate_tokenizer,
)

__all__ = [
    "TokenizerAdapter",
    "AtomTokenizerAdapter",
    "HuggingFaceBPEAdapter",
    "SentencePieceBPEAdapter",
    "SentencePieceUnigramAdapter",
    "CompressionMetrics",
    "CoverageMetrics",
    "PerformanceMetrics",
    "EvaluationReport",
    "evaluate_tokenizer",
]
