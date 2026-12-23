"""Abstract base class for ATOM vocabulary learning algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod

from atom_tokenizer.config import TrainerConfig
from atom_tokenizer.vocabulary import Vocabulary


class BaseTrainerAlgorithm(ABC):
    """Interface for vocabulary learning algorithms."""

    name: str = "base"

    @abstractmethod
    def train(self, chunk_counts: dict[bytes, int], config: TrainerConfig) -> Vocabulary:
        """Learn a Vocabulary from weighted pre-tokenized byte chunks."""
        raise NotImplementedError
