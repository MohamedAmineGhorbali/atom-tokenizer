"""Unicode normalization and boundary-aware pre-tokenization."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterator

import regex

from atom_tokenizer.config import NormalizationConfig, PreTokenizationConfig


class TextNormalizer:
    """Deterministic, configurable Unicode text normalizer."""

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self.config = config or NormalizationConfig()
        self._ws_re = re.compile(r"[ \t]+")

    def normalize(self, text: str) -> str:
        """Apply configured normalization steps to input text."""
        if not text:
            return text

        out = text
        if self.config.form != "none":
            out = unicodedata.normalize(self.config.form, out)

        if self.config.strip_accents:
            decomposed = unicodedata.normalize("NFD", out)
            out = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
            if self.config.form in ("NFC", "NFKC"):
                out = unicodedata.normalize(self.config.form, out)

        if self.config.lowercase:
            out = out.lower()

        if self.config.collapse_whitespace:
            out = self._ws_re.sub(" ", out)

        return out


class PreTokenizer:
    """Lossless, boundary-aware pre-tokenizer.

    Guarantees that ``"".join(pre_tokenizer.split(text)) == text`` for all valid
    Unicode strings.
    """

    def __init__(self, config: PreTokenizationConfig | None = None) -> None:
        self.config = config or PreTokenizationConfig()
        self._pattern = self._compile_pattern()

    def _compile_pattern(self) -> regex.Pattern[str] | None:
        if self.config.mode == "none":
            return None
        if self.config.mode == "whitespace":
            return regex.compile(r"\S+|\s+")

        # mode == "atom"
        parts: list[str] = []
        if self.config.split_contractions:
            parts.append(r"'(?:[sdmt]|ll|ve|re)")
        parts.append(r" ?\p{L}+")
        if self.config.digit_group_size > 0:
            parts.append(rf"\p{{N}}{{1,{self.config.digit_group_size}}}")
        else:
            parts.append(r"\p{N}+")
        parts.append(r" ?[^\s\p{L}\p{N}]+")
        parts.append(r"\s*[\r\n]+")
        parts.append(r"\s+(?!\S)")
        parts.append(r"\s+")
        return regex.compile("|".join(parts), flags=regex.IGNORECASE)

    def _split_oversized_utf8(self, chunk: str) -> Iterator[str]:
        """Split a chunk exceeding max_chunk_bytes on character boundaries."""
        max_bytes = self.config.max_chunk_bytes
        if len(chunk.encode("utf-8")) <= max_bytes:
            yield chunk
            return

        buf: list[str] = []
        buf_bytes = 0
        for ch in chunk:
            ch_bytes = len(ch.encode("utf-8"))
            if buf and buf_bytes + ch_bytes > max_bytes:
                yield "".join(buf)
                buf = [ch]
                buf_bytes = ch_bytes
            else:
                buf.append(ch)
                buf_bytes += ch_bytes
        if buf:
            yield "".join(buf)

    def split(self, text: str) -> list[str]:
        """Split text into lossless pre-tokens."""
        if not text:
            return []

        if self._pattern is None:
            return list(self._split_oversized_utf8(text))

        chunks: list[str] = []
        for match in self._pattern.finditer(text):
            piece = match.group(0)
            if len(piece.encode("utf-8")) <= self.config.max_chunk_bytes:
                chunks.append(piece)
            else:
                chunks.extend(self._split_oversized_utf8(piece))
        return chunks

    def iter_split(self, text: str) -> Iterator[str]:
        """Stream pre-tokens without materializing the full list."""
        if not text:
            return
        if self._pattern is None:
            yield from self._split_oversized_utf8(text)
            return
        for match in self._pattern.finditer(text):
            piece = match.group(0)
            if len(piece.encode("utf-8")) <= self.config.max_chunk_bytes:
                yield piece
            else:
                yield from self._split_oversized_utf8(piece)
