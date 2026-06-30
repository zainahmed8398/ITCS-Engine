"""
Abstract Strategy interface and StrategyResult.

All four inference-time compute scaling strategies inherit from
:class:`Strategy` and return a :class:`StrategyResult`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from itcs.candidate import Candidate


@dataclass
class StrategyResult:
    """The output of any strategy's :meth:`run` method.

    Attributes:
        answer: The final selected answer text.
        candidates: All candidates generated during execution, each
            with its reward (if applicable).  Sorted by quality where
            meaningful (best first for Best-of-N, by vote count for
            Self-Consistency, etc.).
        metadata: Strategy-specific information such as vote tallies,
            tree statistics, beam counts, or timing data.
    """

    answer: str
    candidates: list[Candidate]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        answer_preview = (
            self.answer[:80] + "..." if len(self.answer) > 80 else self.answer
        )
        return (
            f"StrategyResult("
            f"answer={answer_preview!r}, "
            f"num_candidates={len(self.candidates)})"
        )


class Strategy(ABC):
    """Abstract base class for inference-time compute scaling strategies.

    Subclasses must implement :meth:`run`.

    The typical lifecycle:

    1. Instantiate with an ``InferenceEngine``, optional ``Verifier``,
       and strategy-specific hyperparameters.
    2. Call ``strategy.run(prompt)`` to execute.
    3. Inspect the returned :class:`StrategyResult`.
    """

    @abstractmethod
    def run(self, prompt: str, **kwargs: Any) -> StrategyResult:
        """Execute the strategy on the given *prompt*.

        Args:
            prompt: The input prompt / question.
            **kwargs: Strategy-specific overrides.

        Returns:
            A :class:`StrategyResult` containing the best answer and
            all generated candidates.
        """
        ...
