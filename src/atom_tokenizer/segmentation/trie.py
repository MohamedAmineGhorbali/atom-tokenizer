"""Compact byte-level Prefix Trie for O(N * L_max) DP segmentation."""

from __future__ import annotations

from typing import Iterator


class ByteTrie:
    """Array-backed prefix trie mapping byte sequences to (token_id, cost)."""

    __slots__ = ("children", "token_ids", "costs", "max_len")

    def __init__(self) -> None:
        self.children: list[dict[int, int]] = [{}]
        self.token_ids: list[int] = [-1]
        self.costs: list[float] = [0.0]
        self.max_len: int = 0

    def insert(self, piece: bytes, token_id: int, cost: float) -> None:
        """Insert a byte piece with its token ID and segmentation cost."""
        node = 0
        children = self.children
        for b in piece:
            nxt = children[node].get(b)
            if nxt is None:
                nxt = len(children)
                children[node][b] = nxt
                children.append({})
                self.token_ids.append(-1)
                self.costs.append(0.0)
            node = nxt
        self.token_ids[node] = token_id
        self.costs[node] = cost
        if len(piece) > self.max_len:
            self.max_len = len(piece)

    def iter_prefixes(self, data: bytes, start: int) -> Iterator[tuple[int, int, float]]:
        """Yield (end_index, token_id, cost) for all matching vocabulary prefixes at ``start``."""
        node = 0
        n = len(data)
        limit = start + self.max_len
        if limit > n:
            limit = n
        children = self.children
        token_ids = self.token_ids
        costs = self.costs

        for pos in range(start, limit):
            nxt = children[node].get(data[pos])
            if nxt is None:
                break
            node = nxt
            tid = token_ids[node]
            if tid != -1:
                yield pos + 1, tid, costs[node]
