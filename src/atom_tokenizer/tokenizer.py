"""Public Tokenizer API for ATOM Tokenizer."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence

from atom_tokenizer.config import TokenizerConfig, TrainerConfig
from atom_tokenizer.normalization import PreTokenizer, TextNormalizer
from atom_tokenizer.segmentation import SegmentationEngine
from atom_tokenizer.serialization import load_tokenizer_artifact, save_tokenizer_artifact
from atom_tokenizer.trainer import TokenizerTrainer
from atom_tokenizer.vocabulary import Vocabulary


class Tokenizer:
    """Adaptive Trie-Optimized Minimum-cost (ATOM) Tokenizer."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        config: TokenizerConfig | None = None,
    ) -> None:
        self.vocabulary = vocabulary
        self.config = config or TokenizerConfig(special_tokens=list(vocabulary.special_tokens))
        self.normalizer = TextNormalizer(self.config.normalization)
        self.pre_tokenizer = PreTokenizer(self.config.pre_tokenization)
        self.engine = SegmentationEngine(self.vocabulary, self.config.segmentation)
        self._rng = random.Random(self.config.seed)

    @property
    def vocab_size(self) -> int:
        return self.vocabulary.vocab_size

    @property
    def pad_token_id(self) -> int | None:
        return self.vocabulary.get_token_id(self.config.pad_token)

    @property
    def unk_token_id(self) -> int | None:
        return self.vocabulary.get_token_id(self.config.unk_token)

    @property
    def bos_token_id(self) -> int | None:
        return self.vocabulary.get_token_id(self.config.bos_token)

    @property
    def eos_token_id(self) -> int | None:
        return self.vocabulary.get_token_id(self.config.eos_token)

    @classmethod
    def train(
        cls,
        files: Sequence[str | Path],
        *,
        vocab_size: int | None = None,
        config: TrainerConfig | None = None,
        file_format: str | None = None,
        text_field: str = "text",
    ) -> Tokenizer:
        """Train a new ATOM Tokenizer from plain-text or JSONL files.

        Pass either ``vocab_size`` (uses default ``TrainerConfig``) or ``config``.
        If both are provided with conflicting sizes, raises ``ValueError``.
        """
        if config is None:
            cfg = TrainerConfig(vocab_size=32000 if vocab_size is None else vocab_size)
        else:
            if vocab_size is not None and vocab_size != config.vocab_size:
                raise ValueError(
                    f"Conflicting vocab_size={vocab_size} and config.vocab_size={config.vocab_size}. "
                    "Pass only one or ensure they match."
                )
            cfg = config
        trainer = TokenizerTrainer(cfg)
        vocab, tok_cfg = trainer.train_from_files(
            files, file_format=file_format, text_field=text_field
        )
        return cls(vocab, tok_cfg)

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int | None = None,
        config: TrainerConfig | None = None,
    ) -> Tokenizer:
        """Train a new ATOM Tokenizer from an in-memory iterator of strings."""
        if config is None:
            cfg = TrainerConfig(vocab_size=32000 if vocab_size is None else vocab_size)
        else:
            if vocab_size is not None and vocab_size != config.vocab_size:
                raise ValueError(
                    f"Conflicting vocab_size={vocab_size} and config.vocab_size={config.vocab_size}. "
                    "Pass only one or ensure they match."
                )
            cfg = config
        trainer = TokenizerTrainer(cfg)
        vocab, tok_cfg = trainer.train_from_iterator(texts)
        return cls(vocab, tok_cfg)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        sample: bool | None = None,
        temperature: float | None = None,
    ) -> list[int]:
        """Encode a string into a list of token IDs."""
        ids: list[int] = []
        if add_bos:
            bos_id = self.bos_token_id
            if bos_id is not None:
                ids.append(bos_id)

        if text:
            effective_sample = self.config.segmentation.sample if sample is None else sample
            effective_temp = self.config.segmentation.temperature if temperature is None else temperature
            normalized = self.normalizer.normalize(text)
            chunks = [c.encode("utf-8") for c in self.pre_tokenizer.iter_split(normalized)]
            ids.extend(
                self.engine.segment_chunks(
                    chunks,
                    sample=effective_sample,
                    temperature=effective_temp,
                    rng=self._rng,
                )
            )

        if add_eos:
            eos_id = self.eos_token_id
            if eos_id is not None:
                ids.append(eos_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into a string."""
        return self.vocabulary.decode_ids(ids, skip_special_tokens=skip_special_tokens)

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        sample: bool | None = None,
        temperature: float | None = None,
    ) -> list[list[int]]:
        """Encode a batch of strings."""
        return [
            self.encode(
                t,
                add_bos=add_bos,
                add_eos=add_eos,
                sample=sample,
                temperature=temperature,
            )
            for t in texts
        ]

    def decode_batch(
        self,
        batch_ids: Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        """Decode a batch of token ID sequences."""
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in batch_ids]

    def tokenize(
        self,
        text: str,
        *,
        sample: bool | None = None,
        temperature: float | None = None,
    ) -> list[str]:
        """Tokenize text into human-readable token strings."""
        ids = self.encode(text, sample=sample, temperature=temperature)
        return [self.vocabulary.get_token(tid) for tid in ids]

    def token_count(self, text: str) -> int:
        """Return the number of tokens produced by encoding ``text``."""
        return len(self.encode(text))

    def get_vocab(self) -> dict[str, int]:
        """Return a copy of the token-to-ID vocabulary mapping."""
        return self.vocabulary.get_vocab()

    def get_token_id(self, token: str) -> int | None:
        """Look up the ID of a token string, or None if absent."""
        return self.vocabulary.get_token_id(token)

    def get_token(self, token_id: int) -> str:
        """Look up the token string for a token ID."""
        return self.vocabulary.get_token(token_id)

    def save(self, path: str | Path) -> None:
        """Save the tokenizer to a JSON artifact."""
        save_tokenizer_artifact(path, self.vocabulary, self.config)

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        """Load a tokenizer from a JSON artifact."""
        vocab, config = load_tokenizer_artifact(path)
        return cls(vocab, config)
