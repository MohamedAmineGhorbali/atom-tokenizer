"""Explicit configuration dataclasses for ATOM Tokenizer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


NormalizationForm = Literal["NFC", "NFKC", "NFD", "NFKD", "none"]
PreTokenizationMode = Literal["atom", "whitespace", "none"]
SegmentationObjective = Literal["probabilistic", "min_piece"]
TieBreakingMode = Literal["longest_first", "shortest_first"]
TrainingAlgorithm = Literal["unigram_mdl", "pmi_minpiece"]


@dataclass(slots=True)
class NormalizationConfig:
    """Configuration for Unicode normalization and text preprocessing.

    Note: ``collapse_whitespace`` collapses runs of spaces and tabs (``[ \\t]+``)
    to a single space while preserving newlines.
    """

    form: NormalizationForm = "NFC"
    lowercase: bool = False
    strip_accents: bool = False
    collapse_whitespace: bool = False

    def __post_init__(self) -> None:
        valid_forms = ("NFC", "NFKC", "NFD", "NFKD", "none")
        if self.form not in valid_forms:
            raise ValueError(f"Invalid normalization form: {self.form!r}. Expected one of {valid_forms}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizationConfig:
        return cls(**data)


@dataclass(slots=True)
class PreTokenizationConfig:
    """Configuration for boundary-aware pre-tokenization."""

    mode: PreTokenizationMode = "atom"
    digit_group_size: int = 3
    split_contractions: bool = True
    max_chunk_bytes: int = 1024

    def __post_init__(self) -> None:
        valid_modes = ("atom", "whitespace", "none")
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid pre-tokenization mode: {self.mode!r}. Expected one of {valid_modes}.")
        if self.digit_group_size < 0:
            raise ValueError("digit_group_size must be >= 0.")
        if self.max_chunk_bytes < 16:
            raise ValueError("max_chunk_bytes must be >= 16.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreTokenizationConfig:
        return cls(**data)


@dataclass(slots=True)
class SegmentationConfig:
    """Configuration for the dynamic-programming segmentation engine."""

    objective: SegmentationObjective = "probabilistic"
    fallback_cost: float = 20.0
    tie_breaking: TieBreakingMode = "longest_first"
    sample: bool = False
    temperature: float = 1.0

    def __post_init__(self) -> None:
        valid_objectives = ("probabilistic", "min_piece")
        if self.objective not in valid_objectives:
            raise ValueError(f"Invalid objective: {self.objective!r}. Expected one of {valid_objectives}.")
        valid_ties = ("longest_first", "shortest_first")
        if self.tie_breaking not in valid_ties:
            raise ValueError(f"Invalid tie_breaking: {self.tie_breaking!r}. Expected one of {valid_ties}.")
        if self.fallback_cost <= 0:
            raise ValueError("fallback_cost must be > 0.")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SegmentationConfig:
        return cls(**data)


@dataclass(slots=True)
class TrainerConfig:
    """Configuration for vocabulary training."""

    vocab_size: int = 32000
    algorithm: TrainingAlgorithm = "unigram_mdl"
    special_tokens: list[str] = field(default_factory=lambda: ["<pad>", "<unk>", "<bos>", "<eos>"])
    max_piece_length: int = 16
    min_frequency: int = 2
    seed: int = 42
    num_iterations: int = 4
    seed_vocab_multiplier: int = 4
    prune_fraction: float = 0.2
    mdl_length_penalty: float = 0.05
    pmi_beta: float = 0.5
    pmi_batch_merges: int = 256
    max_unique_chunks: int = 200_000
    max_pmi_bigrams: int = 1_000_000
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    pre_tokenization: PreTokenizationConfig = field(default_factory=PreTokenizationConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)

    def __post_init__(self) -> None:
        min_vocab = 256 + len(self.special_tokens)
        if self.vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be at least 256 + len(special_tokens) = {min_vocab} "
                "to accommodate byte fallback and special tokens."
            )
        valid_algos = ("unigram_mdl", "pmi_minpiece")
        if self.algorithm not in valid_algos:
            raise ValueError(f"Invalid algorithm: {self.algorithm!r}. Expected one of {valid_algos}.")
        if self.max_piece_length < 2:
            raise ValueError("max_piece_length must be >= 2.")
        if self.min_frequency < 1:
            raise ValueError("min_frequency must be >= 1.")
        if self.num_iterations < 1:
            raise ValueError("num_iterations must be >= 1.")
        if self.seed_vocab_multiplier < 1:
            raise ValueError("seed_vocab_multiplier must be >= 1.")
        if self.pmi_batch_merges < 1:
            raise ValueError("pmi_batch_merges must be >= 1.")
        if self.max_unique_chunks < 1:
            raise ValueError("max_unique_chunks must be >= 1.")
        if self.max_pmi_bigrams < 1:
            raise ValueError("max_pmi_bigrams must be >= 1.")
        if not (0.0 < self.prune_fraction < 1.0):
            raise ValueError("prune_fraction must be in (0, 1).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainerConfig:
        d = dict(data)
        if "normalization" in d and isinstance(d["normalization"], dict):
            d["normalization"] = NormalizationConfig.from_dict(d["normalization"])
        if "pre_tokenization" in d and isinstance(d["pre_tokenization"], dict):
            d["pre_tokenization"] = PreTokenizationConfig.from_dict(d["pre_tokenization"])
        if "segmentation" in d and isinstance(d["segmentation"], dict):
            d["segmentation"] = SegmentationConfig.from_dict(d["segmentation"])
        return cls(**d)


@dataclass(slots=True)
class TokenizerConfig:
    """Complete runtime configuration for an ATOM Tokenizer."""

    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    pre_tokenization: PreTokenizationConfig = field(default_factory=PreTokenizationConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    special_tokens: list[str] = field(default_factory=lambda: ["<pad>", "<unk>", "<bos>", "<eos>"])
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"
    algorithm: str = "unigram_mdl"
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenizerConfig:
        d = dict(data)
        if "normalization" in d and isinstance(d["normalization"], dict):
            d["normalization"] = NormalizationConfig.from_dict(d["normalization"])
        if "pre_tokenization" in d and isinstance(d["pre_tokenization"], dict):
            d["pre_tokenization"] = PreTokenizationConfig.from_dict(d["pre_tokenization"])
        if "segmentation" in d and isinstance(d["segmentation"], dict):
            d["segmentation"] = SegmentationConfig.from_dict(d["segmentation"])
        return cls(**d)
