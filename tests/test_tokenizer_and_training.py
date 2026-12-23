"""End-to-end tests for Tokenizer training, encoding, decoding, and serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from atom_tokenizer import (
    SegmentationConfig,
    Tokenizer,
    TrainerConfig,
)


SAMPLE_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Tokenization is more than compression in modern language models.",
    "Minimum-cost segmentation finds optimal subword sequences over a prefix trie.",
    "def fibonacci(n: int) -> int:\n    return n if n <= 1 else fibonacci(n - 1) + fibonacci(n - 2)",
    "Multilingual text: café, naïve, résumé, مرحبا, 日本語, Привет, 🚀✨.",
    "Arithmetic: 123 + 456 = 579; 2026-12-23T17:00:00Z.",
] * 25


@pytest.mark.parametrize("algorithm,objective", [
    ("unigram_mdl", "probabilistic"),
    ("unigram_mdl", "min_piece"),
    ("pmi_minpiece", "min_piece"),
    ("pmi_minpiece", "probabilistic"),
])
def test_train_encode_decode_save_load(tmp_path: Path, algorithm: str, objective: str) -> None:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("\n".join(SAMPLE_CORPUS), encoding="utf-8")

    cfg = TrainerConfig(
        vocab_size=400,
        algorithm=algorithm,  # type: ignore[arg-type]
        min_frequency=2,
        segmentation=SegmentationConfig(objective=objective),  # type: ignore[arg-type]
    )
    tok = Tokenizer.train([corpus_path], config=cfg)
    assert tok.vocab_size <= 400
    assert tok.vocab_size >= 260

    test_strings = [
        "The quick brown fox jumps over the lazy dog.",
        "Unseen characters: Ω≈ç√∫˜µ≤≥÷ 🌍🧪!",
        "def add(a, b): return a + b",
        "Numbers: 9876543210",
    ]
    for s in test_strings:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        assert tok.token_count(s) == len(ids)
        assert len(tok.tokenize(s)) == len(ids)

    # Batch APIs & special tokens
    batch_ids = tok.encode_batch(test_strings, add_bos=True, add_eos=True)
    assert all(seq[0] == tok.bos_token_id and seq[-1] == tok.eos_token_id for seq in batch_ids)
    assert tok.decode_batch(batch_ids, skip_special_tokens=True) == test_strings

    # Vocab lookup APIs
    vocab = tok.get_vocab()
    assert len(vocab) == tok.vocab_size
    assert tok.get_token_id("<pad>") == tok.pad_token_id
    assert tok.get_token(tok.pad_token_id) == "<pad>"  # type: ignore[arg-type]

    # Serialization round-trip
    artifact = tmp_path / "atom.json"
    tok.save(artifact)
    loaded = Tokenizer.load(artifact)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode_batch(test_strings) == tok.encode_batch(test_strings)
    assert loaded.decode_batch(batch_ids) == tok.decode_batch(batch_ids)


def test_deterministic_training() -> None:
    cfg = TrainerConfig(vocab_size=350, algorithm="unigram_mdl", seed=42)
    t1 = Tokenizer.train_from_iterator(SAMPLE_CORPUS, config=cfg)
    t2 = Tokenizer.train_from_iterator(SAMPLE_CORPUS, config=cfg)
    assert t1.get_vocab() == t2.get_vocab()
    assert t1.encode("Tokenization is deterministic!") == t2.encode("Tokenization is deterministic!")
