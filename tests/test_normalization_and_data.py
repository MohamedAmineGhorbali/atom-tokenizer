"""Tests for Unicode normalization, pre-tokenization, and corpus pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from atom_tokenizer.config import NormalizationConfig, PreTokenizationConfig
from atom_tokenizer.data import iter_documents, split_corpus
from atom_tokenizer.normalization import PreTokenizer, TextNormalizer


def test_normalizer_forms() -> None:
    # Decomposed 'e' + combining acute accent -> NFC 'é'
    decomposed = "e\u0301"
    nfc = TextNormalizer(NormalizationConfig(form="NFC")).normalize(decomposed)
    assert nfc == "\u00e9"

    stripped = TextNormalizer(NormalizationConfig(form="NFC", strip_accents=True)).normalize(decomposed)
    assert stripped == "e"

    lowered = TextNormalizer(NormalizationConfig(lowercase=True, collapse_whitespace=True)).normalize(
        "Hello   \t  WORLD"
    )
    assert lowered == "hello world"


def test_pretokenizer_lossless_invariant() -> None:
    samples = [
        "Hello, world! It's 2026-12-23.",
        "def foo(x: int) -> int:\n    return x * 1234567 + 42\n",
        "مرحبا بالعالم! 日本語テスト 🚀🔥 café naïve",
        "a" * 2500,  # exceeds max_chunk_bytes
        "",
    ]
    for mode in ("atom", "whitespace", "none"):
        pt = PreTokenizer(PreTokenizationConfig(mode=mode, max_chunk_bytes=256))
        for text in samples:
            chunks = pt.split(text)
            assert "".join(chunks) == text
            for c in chunks:
                assert len(c.encode("utf-8")) <= 256


def test_corpus_pipeline_and_no_leakage(tmp_path: Path) -> None:
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("doc one\ndoc two\ndoc one\ndoc three\ndoc four\n", encoding="utf-8")

    jsonl_file = tmp_path / "sample.jsonl"
    rows = [{"text": f"jsonl doc {i}"} for i in range(20)]
    jsonl_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    docs = list(iter_documents([txt_file, jsonl_file]))
    assert len(docs) == 25

    train_a, eval_a, stats_a = split_corpus([txt_file, jsonl_file], eval_ratio=0.2, seed=123, deduplicate=True)
    train_b, eval_b, _ = split_corpus([txt_file, jsonl_file], eval_ratio=0.2, seed=123, deduplicate=True)

    assert train_a == train_b
    assert eval_a == eval_b
    assert stats_a.deduplicated_skipped == 1
    assert set(train_a).isdisjoint(set(eval_a))
