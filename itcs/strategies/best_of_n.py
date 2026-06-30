"""
Best-of-N strategy (rejection sampling).

Generates N candidate completions, scores each with a verifier, and
returns the highest-scoring one.
"""

from __future__ import annotations

import logging
from typing import Any

from itcs.candidate import Candidate
from itcs.inference_engine import InferenceEngine
from itcs.strategies.base import Strategy, StrategyResult
from itcs.verifiers.base import Verifier

logger = logging.getLogger(__name__)


class BestOfN(Strategy):
    """Generate N candidates and select the best via a verifier.

    Algorithm:
        1. Sample *n* completions with temperature-based diversity.
        2. Score each candidate using ``verifier.verify()``.
        3. Return the candidate with the highest reward.

    Args:
        engine: The inference engine.
        verifier: A :class:`Verifier` instance for scoring.
        n: Number of candidate completions to generate.
        temperature: Sampling temperature.
        top_p: Nucleus-sampling threshold.
        max_new_tokens: Max tokens per candidate.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        verifier: Verifier,
        n: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_new_tokens: int | None = None,
    ) -> None:
        self.engine = engine
        self.verifier = verifier
        self.n = n
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens

    def run(self, prompt: str, **kwargs: Any) -> StrategyResult:
        """Execute Best-of-N on *prompt*.

        Returns:
            :class:`StrategyResult` with the highest-scoring candidate
            as ``answer``.  ``metadata`` includes ``scores`` (all
            rewards) and ``best_index``.
        """
        n = kwargs.get("n", self.n)
        temperature = kwargs.get("temperature", self.temperature)
        top_p = kwargs.get("top_p", self.top_p)
        max_new_tokens = kwargs.get("max_new_tokens", self.max_new_tokens)

        logger.info("BestOfN: generating %d candidates ...", n)

        # 1. Generate n candidates
        candidates = self.engine.generate(
            prompt,
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

        # 2. Score each candidate
        logger.info("BestOfN: scoring %d candidates ...", len(candidates))
        rewards = self.verifier.verify_batch(candidates)
        for candidate, reward in zip(candidates, rewards):
            candidate.reward = reward

        # 3. Sort by reward (descending) and pick the best
        candidates.sort(key=lambda c: c.reward or float("-inf"), reverse=True)
        best = candidates[0]
        best_index = 0

        logger.info(
            "BestOfN: best candidate index=%d  reward=%.4f",
            best_index,
            best.reward or 0.0,
        )

        return StrategyResult(
            answer=best.text,
            candidates=candidates,
            metadata={
                "scores": [c.reward for c in candidates],
                "best_index": best_index,
                "total_candidates": n,
            },
        )

    def __repr__(self) -> str:
        return (
            f"BestOfN(n={self.n}, "
            f"temperature={self.temperature}, "
            f"verifier={self.verifier!r})"
        )
