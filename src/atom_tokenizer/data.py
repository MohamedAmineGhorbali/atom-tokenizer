"""Reproducible corpus preparation, streaming, and leakage-free splitting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from atom_tokenizer.config import NormalizationConfig
from atom_tokenizer.normalization import TextNormalizer


@dataclass(slots=True)
class CorpusStats:
    """Summary statistics for a processed corpus."""

    num_documents: int
    num_nonempty_documents: int
    total_chars: int
    total_bytes: int
    deduplicated_skipped: int = 0


def _detect_format(path: Path, fmt: str | None) -> str:
    if fmt is not None:
        return fmt
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    return "text"


def iter_documents(
    files: Sequence[str | Path],
    *,
    file_format: str | None = None,
    text_field: str = "text",
    encoding: str = "utf-8",
    errors: str = "strict",
    normalizer: TextNormalizer | None = None,
    skip_empty: bool = True,
) -> Iterator[str]:
    """Stream documents line-by-line from plain-text or JSONL files.

    Plain-text files yield one document per line. JSONL files extract
    ``text_field`` from each JSON object line.
    """
    for file_path in files:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        fmt = _detect_format(path, file_format)
        with path.open("r", encoding=encoding, errors=errors) as f:
            for line_num, raw_line in enumerate(f, start=1):
                if fmt == "jsonl":
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON in {path}:{line_num}: {exc}") from exc
                    if not isinstance(obj, dict) or text_field not in obj:
                        continue
                    text = str(obj[text_field])
                else:
                    text = raw_line.rstrip("\r\n")

                if normalizer is not None:
                    text = normalizer.normalize(text)

                if skip_empty and not text:
                    continue
                yield text


def split_corpus(
    files: Sequence[str | Path],
    *,
    eval_ratio: float = 0.1,
    seed: int = 42,
    deduplicate: bool = True,
    file_format: str | None = None,
    text_field: str = "text",
    errors: str = "strict",
    normalization: NormalizationConfig | None = None,
) -> tuple[list[str], list[str], CorpusStats]:
    """Deterministically split corpus into train and eval sets without leakage.

    Uses SHA-256 content hashing combined with ``seed`` so identical documents
    always hash to the same split bucket (preventing train/eval leakage).
    When ``deduplicate=True`` (recommended), exact duplicate documents are
    collapsed to reduce redundancy.
    """
    if not (0.0 < eval_ratio < 1.0):
        raise ValueError("eval_ratio must be in (0, 1).")

    normalizer = TextNormalizer(normalization) if normalization is not None else None
    seen_hashes: set[bytes] = set()
    train_docs: list[str] = []
    eval_docs: list[str] = []

    num_docs = 0
    num_nonempty = 0
    total_chars = 0
    total_bytes = 0
    skipped = 0

    seed_bytes = seed.to_bytes(8, "little", signed=True)
    threshold = int(eval_ratio * (1 << 32))

    for doc in iter_documents(
        files,
        file_format=file_format,
        text_field=text_field,
        errors=errors,
        normalizer=normalizer,
        skip_empty=True,
    ):
        num_docs += 1
        doc_bytes = doc.encode("utf-8")
        digest = hashlib.sha256(seed_bytes + doc_bytes).digest()

        if deduplicate:
            if digest in seen_hashes:
                skipped += 1
                continue
            seen_hashes.add(digest)

        num_nonempty += 1
        total_chars += len(doc)
        total_bytes += len(doc_bytes)

        bucket = int.from_bytes(digest[:4], "little")
        if bucket < threshold:
            eval_docs.append(doc)
        else:
            train_docs.append(doc)

    stats = CorpusStats(
        num_documents=num_docs,
        num_nonempty_documents=num_nonempty,
        total_chars=total_chars,
        total_bytes=total_bytes,
        deduplicated_skipped=skipped,
    )
    return train_docs, eval_docs, stats
