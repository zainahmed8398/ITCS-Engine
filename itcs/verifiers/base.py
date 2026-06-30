"""
Abstract Verifier interface.

A Verifier scores a :class:`~itcs.candidate.Candidate` and assigns a
numerical reward.  Higher rewards indicate better quality.

Users can subclass :class:`Verifier` to plug in custom reward models,
code-execution verifiers, or any domain-specific scoring function.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from itcs.candidate import Candidate


class Verifier(ABC):
    """Base class for all verifiers.

    Subclass this and implement :meth:`verify` to create a custom
    verifier.  Optionally override :meth:`verify_batch` for batched
    scoring optimizations.

    Example — custom verifier::

        from itcs.verifiers.base import Verifier
        from itcs.candidate import Candidate

        class MyRewardModel(Verifier):
            def __init__(self, model_path: str):
                self.rm = load_my_reward_model(model_path)

            def verify(self, candidate: Candidate) -> float:
                return self.rm.score(candidate.prompt, candidate.text)
    """

    @abstractmethod
    def verify(self, candidate: Candidate) -> float:
        """Score a single candidate.

        Args:
            candidate: The candidate to evaluate.  Contains ``prompt``,
                ``text``, ``tokens``, and optionally ``log_probs`` and
                ``token_logits``.

        Returns:
            A float reward.  Higher is better.  The scale is
            verifier-dependent (no fixed range is required).
        """
        ...

    def verify_batch(self, candidates: list[Candidate]) -> list[float]:
        """Score multiple candidates.

        The default implementation calls :meth:`verify` in a loop.
        Override this method if your verifier supports batch-optimized
        scoring (e.g. batched forward pass through a reward model).

        Args:
            candidates: List of candidates to score.

        Returns:
            List of float rewards, one per candidate, in the same order.
        """
        return [self.verify(c) for c in candidates]
