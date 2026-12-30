"""Vocabulary management with special tokens and lossless 256-byte fallback."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

_BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def _byte_token_name(b: int) -> str:
    return f"<0x{b:02X}>"


class Vocabulary:
    """Bijective mapping between token IDs, byte pieces, and display strings.

    Layout:
        [0 .. S-1]          : Special tokens (e.g. <pad>, <unk>, <bos>, <eos>)
        [S .. S+255]        : Canonical 256 single-byte tokens (lossless fallback)
        [S+256 .. V-1]      : Learned multi-byte pieces
    """

    def __init__(
        self,
        special_tokens: Sequence[str] = ("<pad>", "<unk>", "<bos>", "<eos>"),
        fallback_cost: float = 20.0,
    ) -> None:
        seen_special: set[str] = set()
        validated_special: list[str] = []
        for tok in special_tokens:
            if tok in seen_special:
                raise ValueError(f"Duplicate special token: {tok!r}")
            if _BYTE_TOKEN_RE.match(tok):
                raise ValueError(
                    f"Special token {tok!r} collides with canonical byte-fallback token format <0xXX>."
                )
            seen_special.add(tok)
            validated_special.append(tok)

        self.special_tokens: list[str] = validated_special
        self._special_set: set[str] = seen_special
        self.fallback_cost: float = fallback_cost

        self._id_to_piece: list[bytes] = []
        self._id_to_token: list[str] = []
        self._id_to_cost: list[float] = []
        self._piece_to_id: dict[bytes, int] = {}
        self._token_to_id: dict[str, int] = {}

        # 1. Allocate special tokens
        for tok in self.special_tokens:
            idx = len(self._id_to_token)
            self._id_to_piece.append(b"")
            self._id_to_token.append(tok)
            self._id_to_cost.append(0.0)
            self._token_to_id[tok] = idx

        # 2. Allocate 256 canonical single-byte fallback tokens
        self.byte_offset: int = len(self._id_to_token)
        for b in range(256):
            idx = len(self._id_to_token)
            piece = bytes([b])
            name = _byte_token_name(b)
            self._id_to_piece.append(piece)
            self._id_to_token.append(name)
            self._id_to_cost.append(fallback_cost)
            self._piece_to_id[piece] = idx
            self._token_to_id[name] = idx

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    @property
    def num_special_tokens(self) -> int:
        return len(self.special_tokens)

    def _format_piece_display(self, piece: bytes) -> str:
        """Create a unique, human-readable display string for a multi-byte piece."""
        try:
            text = piece.decode("utf-8")
        except UnicodeDecodeError:
            text = None

        if text is not None and text not in self._token_to_id and text not in self._special_set:
            return text

        hex_str = f"<bytes:{piece.hex()}>"
        if hex_str not in self._token_to_id:
            return hex_str

        # Guaranteed unique fallback
        i = 0
        while f"<bytes:{piece.hex()}:{i}>" in self._token_to_id:
            i += 1
        return f"<bytes:{piece.hex()}:{i}>"

    def add_piece(self, piece: bytes, cost: float) -> int:
        """Add or update a byte piece in the vocabulary and return its token ID."""
        if not piece:
            raise ValueError("Cannot add empty byte piece to vocabulary.")
        if not math.isfinite(cost):
            raise ValueError(f"Piece cost must be finite, got {cost!r}.")

        if len(piece) == 1:
            idx = self.byte_offset + piece[0]
            self._id_to_cost[idx] = float(cost)
            return idx

        existing = self._piece_to_id.get(piece)
        if existing is not None:
            self._id_to_cost[existing] = float(cost)
            return existing

        idx = len(self._id_to_token)
        display = self._format_piece_display(piece)
        self._id_to_piece.append(piece)
        self._id_to_token.append(display)
        self._id_to_cost.append(float(cost))
        self._piece_to_id[piece] = idx
        self._token_to_id[display] = idx
        return idx

    def update_cost(self, token_id: int, cost: float) -> None:
        self._id_to_cost[token_id] = float(cost)

    def get_cost(self, token_id: int) -> float:
        return self._id_to_cost[token_id]

    def get_piece(self, token_id: int) -> bytes:
        return self._id_to_piece[token_id]

    def get_token(self, token_id: int) -> str:
        return self._id_to_token[token_id]

    def get_token_id(self, token: str) -> int | None:
        return self._token_to_id.get(token)

    def get_piece_id(self, piece: bytes) -> int | None:
        return self._piece_to_id.get(piece)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._token_to_id)

    def is_special_id(self, token_id: int) -> bool:
        return 0 <= token_id < self.byte_offset

    def iter_pieces(self) -> Iterable[tuple[int, bytes, float]]:
        """Yield (token_id, piece_bytes, cost) for all non-special tokens."""
        for idx in range(self.byte_offset, len(self._id_to_token)):
            yield idx, self._id_to_piece[idx], self._id_to_cost[idx]

    def decode_ids(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of token IDs back into a UTF-8 string."""
        chunks: list[bytes] = []
        for tid in ids:
            if tid < 0 or tid >= len(self._id_to_token):
                raise ValueError(f"Token ID out of range: {tid} (vocab_size={self.vocab_size})")
            if self.is_special_id(tid):
                if not skip_special_tokens:
                    chunks.append(self._id_to_token[tid].encode("utf-8"))
            else:
                chunks.append(self._id_to_piece[tid])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def to_records(self) -> list[dict[str, object]]:
        """Export non-special pieces for deterministic JSON serialization."""
        records: list[dict[str, object]] = []
        for idx in range(self.byte_offset, len(self._id_to_token)):
            cost = self._id_to_cost[idx]
            if not math.isfinite(cost):
                raise ValueError(f"Non-finite cost {cost!r} for token ID {idx} cannot be serialized.")
            records.append(
                {
                    "id": idx,
                    "hex": self._id_to_piece[idx].hex(),
                    "token": self._id_to_token[idx],
                    "cost": cost,
                }
            )
        return records

    @classmethod
    def from_records(
        cls,
        special_tokens: Sequence[str],
        records: Sequence[dict[str, object]],
        fallback_cost: float = 20.0,
    ) -> Vocabulary:
        """Reconstruct a Vocabulary from serialized records."""
        vocab = cls(special_tokens=special_tokens, fallback_cost=fallback_cost)
        sorted_records = sorted(records, key=lambda r: int(r["id"]))  # type: ignore[arg-type]
        seen_bytes = 0
        for rec in sorted_records:
            expected_id = int(rec["id"])  # type: ignore[arg-type]
            piece = bytes.fromhex(str(rec["hex"]))
            cost = float(rec["cost"])  # type: ignore[arg-type]
            assigned_id = vocab.add_piece(piece, cost)
            if assigned_id != expected_id:
                raise ValueError(
                    f"Corrupted vocabulary record: expected ID {expected_id} for piece {piece!r}, "
                    f"but assigned ID {assigned_id} (missing or out-of-order records)."
                )
            if len(piece) == 1:
                seen_bytes += 1
        if seen_bytes != 256:
            raise ValueError(
                f"Corrupted vocabulary record: expected 256 canonical byte records, found {seen_bytes}."
            )
        return vocab
