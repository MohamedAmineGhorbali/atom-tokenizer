"""Unified tokenizer adapters for ATOM and established baselines."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

from atom_tokenizer.config import TrainerConfig
from atom_tokenizer.tokenizer import Tokenizer


class TokenizerAdapter(Protocol):
    name: str

    @property
    def vocab_size(self) -> int: ...

    @property
    def unk_token_id(self) -> int | None: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


class AtomTokenizerAdapter:
    """Adapter for ATOM Tokenizer."""

    def __init__(self, name: str, tokenizer: Tokenizer) -> None:
        self.name = name
        self.tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    @property
    def unk_token_id(self) -> int | None:
        return self.tokenizer.unk_token_id

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    @classmethod
    def train(cls, name: str, train_file: Path, config: TrainerConfig) -> tuple[AtomTokenizerAdapter, float]:
        t0 = time.perf_counter()
        tok = Tokenizer.train([train_file], config=config)
        elapsed = time.perf_counter() - t0
        return cls(name, tok), elapsed


class HuggingFaceBPEAdapter:
    """Adapter for Hugging Face Byte-Level BPE (`tokenizers`)."""

    def __init__(self, name: str, hf_tokenizer: object) -> None:
        self.name = name
        self.tokenizer = hf_tokenizer

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.get_vocab_size())  # type: ignore[attr-defined]

    @property
    def unk_token_id(self) -> int | None:
        return self.tokenizer.token_to_id("<unk>")  # type: ignore[attr-defined]

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text).ids)  # type: ignore[attr-defined]

    def decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids, skip_special_tokens=True))  # type: ignore[attr-defined]

    @classmethod
    def train(cls, name: str, train_file: Path, vocab_size: int) -> tuple[HuggingFaceBPEAdapter, float]:
        from tokenizers import Tokenizer as HFTokenizer
        from tokenizers import decoders, models, pre_tokenizers, trainers

        t0 = time.perf_counter()
        tok = HFTokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        )
        tok.train([str(train_file)], trainer=trainer)
        elapsed = time.perf_counter() - t0
        return cls(name, tok), elapsed


class SentencePieceAdapter:
    """Base adapter for SentencePiece BPE and Unigram models."""

    def __init__(self, name: str, sp_processor: object) -> None:
        self.name = name
        self.sp = sp_processor

    @property
    def vocab_size(self) -> int:
        return int(self.sp.get_piece_size())  # type: ignore[attr-defined]

    @property
    def unk_token_id(self) -> int | None:
        return int(self.sp.unk_id())  # type: ignore[attr-defined]

    def encode(self, text: str) -> list[int]:
        return list(self.sp.encode(text, out_type=int))  # type: ignore[attr-defined]

    def decode(self, ids: list[int]) -> str:
        return str(self.sp.decode(ids))  # type: ignore[attr-defined]


class SentencePieceBPEAdapter(SentencePieceAdapter):
    @classmethod
    def train(
        cls, name: str, train_file: Path, model_prefix: Path, vocab_size: int
    ) -> tuple[SentencePieceBPEAdapter, float]:
        import sentencepiece as spm

        t0 = time.perf_counter()
        spm.SentencePieceTrainer.train(
            input=str(train_file),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            byte_fallback=True,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            minloglevel=2,
        )
        sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
        elapsed = time.perf_counter() - t0
        return cls(name, sp), elapsed


class SentencePieceUnigramAdapter(SentencePieceAdapter):
    @classmethod
    def train(
        cls, name: str, train_file: Path, model_prefix: Path, vocab_size: int
    ) -> tuple[SentencePieceUnigramAdapter, float]:
        import sentencepiece as spm

        t0 = time.perf_counter()
        spm.SentencePieceTrainer.train(
            input=str(train_file),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="unigram",
            byte_fallback=True,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            minloglevel=2,
        )
        sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
        elapsed = time.perf_counter() - t0
        return cls(name, sp), elapsed
