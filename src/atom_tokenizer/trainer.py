"""High-level training orchestrator for ATOM Tokenizer."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from atom_tokenizer.algorithms import BaseTrainerAlgorithm, PMIMinPieceAlgorithm, UnigramMDLAlgorithm
from atom_tokenizer.config import TokenizerConfig, TrainerConfig
from atom_tokenizer.data import iter_documents
from atom_tokenizer.normalization import PreTokenizer, TextNormalizer
from atom_tokenizer.vocabulary import Vocabulary

_ALGORITHMS: dict[str, type[BaseTrainerAlgorithm]] = {
    "unigram_mdl": UnigramMDLAlgorithm,
    "pmi_minpiece": PMIMinPieceAlgorithm,
}


def register_algorithm(name: str, cls: type[BaseTrainerAlgorithm]) -> None:
    """Register a custom vocabulary learning algorithm."""
    _ALGORITHMS[name] = cls


def get_algorithm(name: str) -> BaseTrainerAlgorithm:
    if name not in _ALGORITHMS:
        raise ValueError(f"Unknown algorithm {name!r}. Available: {sorted(_ALGORITHMS)}")
    return _ALGORITHMS[name]()


class TokenizerTrainer:
    """Streams corpora, pre-tokenizes, and trains an ATOM Vocabulary."""

    def __init__(self, config: TrainerConfig | None = None) -> None:
        self.config = config or TrainerConfig()
        self.normalizer = TextNormalizer(self.config.normalization)
        self.pre_tokenizer = PreTokenizer(self.config.pre_tokenization)
        self.algorithm = get_algorithm(self.config.algorithm)

    def count_chunks_from_iterator(self, texts: Iterable[str]) -> dict[bytes, int]:
        """Stream texts, normalize, pre-tokenize, and count UTF-8 byte chunks."""
        counts: Counter[bytes] = Counter()
        for raw in texts:
            if not raw:
                continue
            norm = self.normalizer.normalize(raw)
            for piece in self.pre_tokenizer.iter_split(norm):
                b = piece.encode("utf-8")
                if b:
                    counts[b] += 1
        return dict(counts)

    def count_chunks_from_files(
        self,
        files: Sequence[str | Path],
        *,
        file_format: str | None = None,
        text_field: str = "text",
    ) -> dict[bytes, int]:
        """Stream files and accumulate pre-tokenized byte chunk counts."""
        docs = iter_documents(
            files,
            file_format=file_format,
            text_field=text_field,
            normalizer=None,
            skip_empty=True,
        )
        return self.count_chunks_from_iterator(docs)

    def train_from_chunk_counts(
        self, chunk_counts: dict[bytes, int]
    ) -> tuple[Vocabulary, TokenizerConfig]:
        """Train a Vocabulary from pre-computed chunk counts."""
        vocab = self.algorithm.train(chunk_counts, self.config)
        tok_cfg = TokenizerConfig(
            normalization=self.config.normalization,
            pre_tokenization=self.config.pre_tokenization,
            segmentation=self.config.segmentation,
            special_tokens=list(self.config.special_tokens),
            algorithm=self.config.algorithm,
            seed=self.config.seed,
        )
        return vocab, tok_cfg

    def train_from_iterator(self, texts: Iterable[str]) -> tuple[Vocabulary, TokenizerConfig]:
        """Train a Vocabulary from an iterator of raw strings."""
        chunk_counts = self.count_chunks_from_iterator(texts)
        return self.train_from_chunk_counts(chunk_counts)

    def train_from_files(
        self,
        files: Sequence[str | Path],
        *,
        file_format: str | None = None,
        text_field: str = "text",
    ) -> tuple[Vocabulary, TokenizerConfig]:
        """Train a Vocabulary from plain-text or JSONL files."""
        chunk_counts = self.count_chunks_from_files(
            files, file_format=file_format, text_field=text_field
        )
        return self.train_from_chunk_counts(chunk_counts)
