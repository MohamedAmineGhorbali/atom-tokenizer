"""End-to-end tests for Tokenizer training, encoding, decoding, and serialization."""

from __future__ import annotations

import json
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


def test_nfd_and_lossless_none_normalization() -> None:
    nfd = "e\u0301"  # NFD decomposed e + acute accent
    # Default NFC normalizes NFD -> NFC
    tok_nfc = Tokenizer.train_from_iterator(
        SAMPLE_CORPUS, config=TrainerConfig(vocab_size=300, algorithm="pmi_minpiece")
    )
    assert tok_nfc.decode(tok_nfc.encode(nfd)) == "\u00e9"

    # form="none" preserves exact byte-for-byte NFD round-trip
    from atom_tokenizer import NormalizationConfig

    tok_none = Tokenizer.train_from_iterator(
        SAMPLE_CORPUS,
        config=TrainerConfig(
            vocab_size=300,
            algorithm="pmi_minpiece",
            normalization=NormalizationConfig(form="none"),
        ),
    )
    assert tok_none.decode(tok_none.encode(nfd)) == nfd


def test_vocabulary_and_serialization_edge_cases(tmp_path: Path) -> None:
    from atom_tokenizer.serialization import ARTIFACT_FORMAT_VERSION, load_tokenizer_artifact
    from atom_tokenizer.vocabulary import Vocabulary
    import json

    # Special token collision with <0xNN> and duplicates
    with pytest.raises(ValueError, match="collides"):
        Vocabulary(special_tokens=["<pad>", "<0x00>"])
    with pytest.raises(ValueError, match="Duplicate"):
        Vocabulary(special_tokens=["<pad>", "<pad>"])

    # Piece display collision with special token and partial UTF-8 bytes
    v = Vocabulary(special_tokens=["<pad>", "<unk>"])
    tid_special_coll = v.add_piece(b"<pad>", 1.0)
    assert v.get_token(tid_special_coll) != "<pad>"
    tid_partial = v.add_piece(b"\xff\xfe", 1.5)
    assert v.get_token(tid_partial).startswith("<bytes:")

    # Missing byte record or missing learned piece in from_records raises ValueError
    recs = v.to_records()
    with pytest.raises(ValueError, match="Corrupted vocabulary record"):
        Vocabulary.from_records(["<pad>", "<unk>"], recs[1:])
    with pytest.raises(ValueError, match="Corrupted vocabulary record"):
        Vocabulary.from_records(["<pad>", "<unk>"], recs[:-2] + recs[-1:])

    # Invalid format version in artifact
    bad_art = tmp_path / "bad.json"
    bad_art.write_text(json.dumps({"format_version": "unknown/0.0"}), encoding="utf-8")
    with pytest.raises(ValueError, match=ARTIFACT_FORMAT_VERSION):
        load_tokenizer_artifact(bad_art)


def test_config_validation_and_api_edge_cases(tmp_path: Path) -> None:
    from atom_tokenizer import NormalizationConfig, PreTokenizationConfig

    with pytest.raises(ValueError):
        NormalizationConfig(form="INVALID")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreTokenizationConfig(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreTokenizationConfig(max_chunk_bytes=8)
    with pytest.raises(ValueError):
        SegmentationConfig(temperature=0.0)
    with pytest.raises(ValueError):
        TrainerConfig(vocab_size=100)
    with pytest.raises(ValueError):
        TrainerConfig(pmi_batch_merges=0)

    # Empty corpus / minimal vocab_size (no division by zero or non-finite costs)
    for algo in ("unigram_mdl", "pmi_minpiece"):
        tok = Tokenizer.train_from_iterator(
            [],
            config=TrainerConfig(vocab_size=260, algorithm=algo),  # type: ignore[arg-type]
        )
        assert tok.decode(tok.encode("abc")) == "abc"

    # Conflicting vocab_size and config
    with pytest.raises(ValueError, match="Conflicting"):
        Tokenizer.train_from_iterator(
            SAMPLE_CORPUS, vocab_size=500, config=TrainerConfig(vocab_size=300)
        )

    # JSONL training vs train_from_iterator consistency + no BOS token + out-of-range decode
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text("\n".join(json.dumps({"text": s}) for s in SAMPLE_CORPUS[:20]), encoding="utf-8")
    cfg = TrainerConfig(vocab_size=300, special_tokens=["<pad>"])
    t_file = Tokenizer.train([jsonl], config=cfg)
    t_iter = Tokenizer.train_from_iterator(SAMPLE_CORPUS[:20], config=cfg)
    assert t_file.get_vocab() == t_iter.get_vocab()
    assert t_file.encode("hello", add_bos=True) == t_file.encode("hello", add_bos=False)
    with pytest.raises(ValueError, match="out of range"):
        t_file.decode([99999])

    # SegmentationConfig(sample=True) respected via Tokenizer.encode()
    tok_samp = Tokenizer.train_from_iterator(
        SAMPLE_CORPUS,
        config=TrainerConfig(
            vocab_size=350,
            segmentation=SegmentationConfig(sample=True, temperature=2.0),
        ),
    )
    assert tok_samp.decode(tok_samp.encode("Tokenization is more than compression")) == "Tokenization is more than compression"


def test_concurrent_native_encode_and_force_python(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tok = Tokenizer.train_from_iterator(SAMPLE_CORPUS, vocab_size=350)
    inputs = ["The quick brown fox jumps over the lazy dog."] * 32
    expected = tok.encode_batch(inputs)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(tok.encode, inputs))
    assert results == expected

    # Verify ATOM_FORCE_PYTHON=1 forces pure-Python fallback with identical output
    monkeypatch.setenv("ATOM_FORCE_PYTHON", "1")
    tok_py = Tokenizer(tok.vocabulary, tok.config)
    assert tok_py.engine._native_trie is None
    assert tok_py.encode_batch(inputs) == expected

