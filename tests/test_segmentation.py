"""Tests for ByteTrie and SegmentationEngine."""

from __future__ import annotations

import random

from atom_tokenizer.config import SegmentationConfig
from atom_tokenizer.segmentation import ByteTrie, SegmentationEngine
from atom_tokenizer.vocabulary import Vocabulary


def test_trie_prefix_lookup() -> None:
    trie = ByteTrie()
    trie.insert(b"a", 1, 1.0)
    trie.insert(b"ab", 2, 1.0)
    trie.insert(b"abc", 3, 1.0)

    matches = list(trie.iter_prefixes(b"abcd", 0))
    assert matches == [(1, 1, 1.0), (2, 2, 1.0), (3, 3, 1.0)]
    assert trie.max_len == 3


def test_min_cost_optimality_and_tie_breaking() -> None:
    vocab = Vocabulary(special_tokens=["<pad>"], fallback_cost=10.0)
    # Pieces: "ab" (cost 1.0), "bc" (cost 1.0), "cd" (cost 1.0), "a" (cost 1.0), "d" (cost 1.0)
    # For "abcd":
    #   "ab" + "cd" => cost 2.0 (2 pieces)
    #   "a" + "bc" + "d" => cost 3.0 (3 pieces)
    t_ab = vocab.add_piece(b"ab", 1.0)
    t_cd = vocab.add_piece(b"cd", 1.0)
    vocab.add_piece(b"bc", 1.0)
    vocab.add_piece(b"a", 1.0)
    vocab.add_piece(b"d", 1.0)

    engine = SegmentationEngine(vocab, SegmentationConfig(objective="min_piece", tie_breaking="longest_first"))
    ids = engine.segment_bytes(b"abcd")
    assert ids == [t_ab, t_cd]


def test_tie_breaking_longest_vs_shortest() -> None:
    vocab = Vocabulary(special_tokens=[], fallback_cost=10.0)
    t_ab = vocab.add_piece(b"ab", 1.0)
    t_c = vocab.add_piece(b"c", 1.0)
    t_a = vocab.add_piece(b"a", 1.0)
    t_bc = vocab.add_piece(b"bc", 1.0)

    # Both ["ab", "c"] and ["a", "bc"] have total cost 2.0
    eng_long = SegmentationEngine(vocab, SegmentationConfig(tie_breaking="longest_first"))
    assert eng_long.segment_bytes(b"abc") == [t_ab, t_c]

    eng_short = SegmentationEngine(vocab, SegmentationConfig(tie_breaking="shortest_first"))
    assert eng_short.segment_bytes(b"abc") == [t_a, t_bc]


def test_byte_fallback_and_ffbs_sampling() -> None:
    vocab = Vocabulary(special_tokens=["<unk>"], fallback_cost=10.0)
    vocab.add_piece(b"hello", 1.0)
    vocab.add_piece(b"hel", 1.2)
    vocab.add_piece(b"lo", 1.2)

    engine = SegmentationEngine(vocab, SegmentationConfig(objective="probabilistic"))

    # Unseen emoji falls back to UTF-8 bytes and decodes losslessly
    emoji = "🚀".encode("utf-8")
    ids = engine.segment_bytes(emoji)
    assert len(ids) == len(emoji)
    assert vocab.decode_ids(ids) == "🚀"

    # Subword sampling produces valid decodable sequences
    rng = random.Random(42)
    samples = {
        tuple(engine.segment_bytes(b"hello", sample=True, temperature=2.0, rng=rng))
        for _ in range(30)
    }
    assert len(samples) >= 2
    for s in samples:
        assert vocab.decode_ids(s) == "hello"


def test_native_and_python_dp_equivalence() -> None:
    vocab = Vocabulary(special_tokens=["<pad>"], fallback_cost=10.0)
    vocab.add_piece(b"ab", 1.0)
    vocab.add_piece(b"bc", 1.0)
    vocab.add_piece(b"cd", 1.0)
    vocab.add_piece(b"a", 1.0)
    vocab.add_piece(b"c", 1.0)
    vocab.add_piece(b"d", 1.0)
    vocab.add_piece(b"\x00\x01", 0.5)

    payloads = [
        b"abcd",
        b"abc",
        b"a\x00\x01bcd",
        "🚀 café 日本語".encode("utf-8"),
        b"abcd" * 600,  # > 2048 bytes (heap fallback path in C)
    ]
    for tie in ("longest_first", "shortest_first"):
        cfg = SegmentationConfig(objective="min_piece", tie_breaking=tie)  # type: ignore[arg-type]
        py_eng = SegmentationEngine(vocab, cfg, use_native=False)
        nat_eng = SegmentationEngine(vocab, cfg, use_native=True)
        for p in payloads:
            assert nat_eng.segment_bytes(p) == py_eng.segment_bytes(p)
        assert nat_eng.segment_chunks(payloads) == py_eng.segment_chunks(payloads)


def test_trie_insert_cost_update_behavior() -> None:
    """Verify both ByteTrie.insert and NativeTrie.insert overwrite costs in place."""
    vocab = Vocabulary(special_tokens=[], fallback_cost=10.0)
    t_a = vocab.add_piece(b"a", 2.0)
    t_b = vocab.add_piece(b"b", 2.0)
    t_ab = vocab.add_piece(b"ab", 1.0)

    py_eng = SegmentationEngine(vocab, SegmentationConfig(objective="probabilistic"), use_native=False)
    nat_eng = SegmentationEngine(vocab, SegmentationConfig(objective="probabilistic"), use_native=True)

    assert py_eng.segment_bytes(b"ab") == [t_ab]
    assert nat_eng.segment_bytes(b"ab") == [t_ab]

    # Update cost of b"ab" via re-insert to 10.0 (> 2.0 + 2.0)
    py_eng.trie.insert(b"ab", t_ab, 10.0)
    assert nat_eng._native_trie is not None
    nat_eng._native_trie.insert(b"ab", t_ab, 10.0)

    assert py_eng.segment_bytes(b"ab") == [t_a, t_b]
    assert nat_eng.segment_bytes(b"ab") == [t_a, t_b]


def test_native_and_python_probabilistic_and_large_chunks() -> None:
    """Verify native vs Python equivalence with non-integer float costs and >2048-byte chunks."""
    vocab = Vocabulary(special_tokens=["<pad>"], fallback_cost=18.5)
    vocab.add_piece(b"th", 2.34192837)
    vocab.add_piece(b"the", 1.87234112)
    vocab.add_piece(b"he", 3.11223344)
    vocab.add_piece(b"e", 1.99887766)
    vocab.add_piece(b"t", 2.11223344)
    vocab.add_piece(b"hello", 1.45678901)
    vocab.add_piece(b"hel", 2.22334455)
    vocab.add_piece(b"lo", 2.33445566)

    large_chunk = (b"the hello world " * 200)  # 3200 bytes > STACK_MAX_N (2048)
    chunks = [b"the", b"hello", large_chunk, "café 🚀".encode("utf-8")]

    for tie in ("longest_first", "shortest_first"):
        cfg = SegmentationConfig(objective="probabilistic", tie_breaking=tie)  # type: ignore[arg-type]
        py_eng = SegmentationEngine(vocab, cfg, use_native=False)
        nat_eng = SegmentationEngine(vocab, cfg, use_native=True)
        for c in chunks:
            assert nat_eng.segment_bytes(c) == py_eng.segment_bytes(c)
        assert nat_eng.segment_chunks(chunks) == py_eng.segment_chunks(chunks)


def test_native_c_api_edge_cases() -> None:
    """Verify C11 API handles NULL pointers, n=0, negative chunk_lens, and small num_tokens."""
    import ctypes
    from atom_tokenizer.segmentation.native import _LIB, NativeTrie

    assert _LIB is not None
    nt = NativeTrie(64)
    nt.insert(b"ab", 5, 1.0)

    out = (ctypes.c_int32 * 8)()
    # NULL out_ids must return -1 even if n == 0 or n > 0
    assert _LIB.atom_trie_segment(nt._ptr, b"ab", 2, 1, None) == -1
    assert _LIB.atom_trie_segment(None, b"ab", 2, 1, out) == -1
    assert _LIB.atom_trie_segment(nt._ptr, b"", 0, 1, out) == 0

    # Negative chunk_lens in batch must return -1
    neg_lens = (ctypes.c_int32 * 1)(-5)
    assert _LIB.atom_trie_segment_batch(nt._ptr, b"ab", neg_lens, 1, 1, out) == -1

    # num_tokens smaller than max token id (5) must not OOB-write out_counts
    counts = (ctypes.c_double * 2)()
    pos_lens = (ctypes.c_int32 * 1)(2)
    weights = (ctypes.c_int64 * 1)(3)
    assert _LIB.atom_trie_viterbi_counts(nt._ptr, b"ab", pos_lens, weights, 1, counts, 2) == 0
    assert counts[0] == 0.0 and counts[1] == 0.0
    assert _LIB.atom_trie_viterbi_counts(nt._ptr, b"ab", neg_lens, weights, 1, counts, 2) == -1
    assert _LIB.atom_trie_viterbi_counts(nt._ptr, b"ab", pos_lens, weights, 1, counts, 0) == -1


