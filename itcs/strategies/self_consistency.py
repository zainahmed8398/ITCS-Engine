"""
Self-Consistency strategy.

Generates multiple chain-of-thought reasoning paths and selects the
final answer via majority voting.  Does **not** require a verifier.

Reference: Wang et al., "Self-Consistency Improves Chain of Thought
Reasoning in Language Models" (2022).
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from itcs.candidate import Candidate
from itcs.inference_engine import InferenceEngine
from itcs.strategies.base import Strategy, StrategyResult
from itcs.utils.answer_extraction import extract_answer, normalize_answer

logger = logging.getLogger(__name__)


class SelfConsistency(Strategy):
    """Majority-voting over diverse chain-of-thought completions.

    **No verifier required.**

    Algorithm:
        1. Generate *n* completions at temperature > 0 for diversity.
        2. Extract the final answer from each using *answer_pattern*.
        3. Normalize and count answers (majority vote).
        4. Return the most frequent answer.

    Args:
        engine: The inference engine to generate with.
        n: Number of diverse completions to sample.
        temperature: Sampling temperature.  Should be > 0 (e.g. 0.7)
            to produce diverse reasoning paths.
        top_p: Nucleus-sampling threshold.
        answer_pattern: Regex with one capture group used to extract
            the final answer from each completion.
        max_new_tokens: Max tokens per completion.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        n: int = 10,
        temperature: float = 0.7,
        top_p: float = 0.95,
        answer_pattern: str = r"(?i)(?:the answer is|answer:)\s*(.+?)[\.\n$]",
        max_new_tokens: int | None = None,
    ) -> None:
        self.engine = engine
        self.n = n
        self.temperature = temperature
        self.top_p = top_p
        self.answer_pattern = answer_pattern
        self.max_new_tokens = max_new_tokens

    def run(self, prompt: str, **kwargs: Any) -> StrategyResult:
        """Execute self-consistency on *prompt*.

        Returns:
            :class:`StrategyResult` with the majority-voted answer.
            ``metadata`` contains ``votes`` (a dict of answer → count)
            and ``confidence`` (winning votes / total extractable).
        """
        n = kwargs.get("n", self.n)
        temperature = kwargs.get("temperature", self.temperature)
        top_p = kwargs.get("top_p", self.top_p)
        max_new_tokens = kwargs.get("max_new_tokens", self.max_new_tokens)

        logger.info("SelfConsistency: generating %d samples ...", n)

        # 1. Generate n diverse completions
        candidates = self.engine.generate(
            prompt,
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

        # 2. Extract final answers
        extracted: list[str | None] = []
        for c in candidates:
            raw = extract_answer(c.text, self.answer_pattern)
            if raw is not None:
                normalized = normalize_answer(raw)
                extracted.append(normalized)
                c.metadata["extracted_answer"] = normalized
            else:
                extracted.append(None)
                c.metadata["extracted_answer"] = None

        # 3. Majority vote (ignoring None)
        valid_answers = [a for a in extracted if a is not None]

        if not valid_answers:
            logger.warning(
                "SelfConsistency: could not extract any answers. "
                "Falling back to the first completion."
            )
            return StrategyResult(
                answer=candidates[0].text,
                candidates=candidates,
                metadata={
                    "votes": {},
                    "confidence": 0.0,
                    "extraction_failures": len(extracted),
                },
            )

        vote_counts = Counter(valid_answers)
        winner, winner_count = vote_counts.most_common(1)[0]
        confidence = winner_count / len(valid_answers)

        logger.info(
            "SelfConsistency: winner=%r  votes=%d/%d  confidence=%.2f",
            winner,
            winner_count,
            len(valid_answers),
            confidence,
        )

        # Sort candidates: those matching the winner first
        candidates.sort(
            key=lambda c: (c.metadata.get("extracted_answer") == winner),
            reverse=True,
        )

        return StrategyResult(
            answer=winner,
            candidates=candidates,
            metadata={
                "votes": dict(vote_counts),
                "confidence": confidence,
                "total_samples": n,
                "extraction_failures": sum(
                    1 for a in extracted if a is None
                ),
            },
        )

    def __repr__(self) -> str:
        return (
            f"SelfConsistency(n={self.n}, "
            f"temperature={self.temperature})"
        )
