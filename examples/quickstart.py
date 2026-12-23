"""Quickstart example for ATOM Tokenizer."""

from __future__ import annotations

import tempfile
from pathlib import Path

from atom_tokenizer import SegmentationConfig, Tokenizer, TrainerConfig


def main() -> None:
    corpus = [
        "ATOM is an Adaptive Trie-Optimized Minimum-cost tokenizer.",
        "Minimum-cost segmentation finds the optimal sequence of subword pieces.",
        "def attention(q, k, v): return softmax(q @ k.T) @ v",
        "Multilingual: café, مرحبا, 日本語, Привет, 🚀!",
    ] * 50

    with tempfile.TemporaryDirectory() as tmp:
        corpus_path = Path(tmp) / "corpus.txt"
        corpus_path.write_text("\n".join(corpus), encoding="utf-8")

        config = TrainerConfig(
            vocab_size=512,
            algorithm="unigram_mdl",
            segmentation=SegmentationConfig(objective="probabilistic"),
        )
        tokenizer = Tokenizer.train([corpus_path], config=config)

        sample = "Minimum-cost tokenization in Python: def f(x): return x + 42 🚀"
        ids = tokenizer.encode(sample)
        tokens = tokenizer.tokenize(sample)
        decoded = tokenizer.decode(ids)

        print(f"Vocab size : {tokenizer.vocab_size}")
        print(f"Token count: {tokenizer.token_count(sample)}")
        print(f"Tokens     : {tokens}")
        print(f"Round-trip : {decoded == sample}")

        artifact = Path(tmp) / "tokenizer.json"
        tokenizer.save(artifact)
        loaded = Tokenizer.load(artifact)
        assert loaded.encode(sample) == ids


if __name__ == "__main__":
    main()
