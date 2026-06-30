"""
Log-probability based verifier.

Scores candidates by their length-normalized log-probability under the
model.  This is the fastest off-the-shelf verifier — it requires at most
one forward pass and no additional model.
"""

from __future__ import annotations

from itcs.candidate import Candidate
from itcs.inference_engine import InferenceEngine
from itcs.verifiers.base import Verifier


class LogProbVerifier(Verifier):
    """Scores candidates using their sequence log-probability.

    If the candidate already has ``log_probs`` populated (which is the
    default when using :meth:`InferenceEngine.generate`), the verifier
    uses those directly — **zero additional inference cost**.

    If ``log_probs`` is missing, it falls back to
    :meth:`InferenceEngine.score_text` (one forward pass).

    Args:
        engine: The inference engine (used only as fallback).
        length_normalize: If ``True`` (default), divides the total
            log-prob by the number of tokens so that longer outputs are
            not unfairly penalized.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        length_normalize: bool = True,
    ) -> None:
        self.engine = engine
        self.length_normalize = length_normalize

    def verify(self, candidate: Candidate) -> float:
        """Return the (optionally length-normalized) log-probability."""
        # Fast path — log_probs already attached to the candidate
        if candidate.log_probs is not None and len(candidate.log_probs) > 0:
            total = sum(candidate.log_probs)
            if self.length_normalize and len(candidate.log_probs) > 0:
                return total / len(candidate.log_probs)
            return total

        # Slow path — recompute via a forward pass
        total = self.engine.score_text(candidate.prompt, candidate.text)
        if self.length_normalize and candidate.num_tokens > 0:
            return total / candidate.num_tokens
        return total

    def __repr__(self) -> str:
        return f"LogProbVerifier(length_normalize={self.length_normalize})"
