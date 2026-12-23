"""Deterministic JSON serialization for ATOM Tokenizer artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from atom_tokenizer.config import TokenizerConfig
from atom_tokenizer.vocabulary import Vocabulary

ARTIFACT_FORMAT_VERSION = "atom-tokenizer/1.0"


def save_tokenizer_artifact(
    path: str | Path,
    vocabulary: Vocabulary,
    config: TokenizerConfig,
) -> None:
    """Save vocabulary and configuration to a deterministic JSON file."""
    payload = {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "config": config.to_dict(),
        "special_tokens": vocabulary.special_tokens,
        "vocab": vocabulary.to_records(),
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_tokenizer_artifact(path: str | Path) -> tuple[Vocabulary, TokenizerConfig]:
    """Load vocabulary and configuration from a JSON artifact."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Tokenizer artifact not found: {in_path}")
    with in_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    version = payload.get("format_version")
    if version != ARTIFACT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported tokenizer artifact format version: {version!r} "
            f"(expected {ARTIFACT_FORMAT_VERSION!r})."
        )

    config = TokenizerConfig.from_dict(payload["config"])
    special_tokens = payload["special_tokens"]
    records = payload["vocab"]
    vocab = Vocabulary.from_records(
        special_tokens=special_tokens,
        records=records,
        fallback_cost=config.segmentation.fallback_cost,
    )
    return vocab, config
