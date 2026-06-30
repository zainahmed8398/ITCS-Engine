"""
Candidate — The core data object representing a single generated output.

Every strategy produces a list of Candidates. Each Candidate carries the
generated text, the prompt that produced it, token-level information
(IDs, logits, log-probabilities), and an optional reward assigned by a Verifier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Candidate:
    """A single generated output from the InferenceEngine.

    Attributes:
        text: The full generated text (decoded tokens).
        prompt: The input prompt that produced this candidate.
        tokens: Token IDs of the generated text.
        token_logits: Per-token logit vectors over the full vocabulary.
            Shape conceptually: (num_generated_tokens, vocab_size).
            This is ``None`` by default and only populated when
            ``InferenceEngine.generate_with_logits`` is used.
        log_probs: Per-token log-probabilities of the *chosen* tokens.
            Length matches ``tokens``. Populated by default during generation.
        reward: Score assigned by a :class:`Verifier`. ``None`` until a
            verifier is invoked on this candidate.
        metadata: Strategy-specific extras (e.g. vote counts, tree depth).
    """

    text: str
    prompt: str
    tokens: list[int] = field(default_factory=list)
    token_logits: list[list[float]] | None = None
    log_probs: list[float] | None = None
    reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def num_tokens(self) -> int:
        """Number of generated tokens."""
        return len(self.tokens)

    @property
    def total_log_prob(self) -> float | None:
        """Sum of per-token log-probabilities.

        Returns ``None`` if log_probs is not available.
        """
        if self.log_probs is None or len(self.log_probs) == 0:
            return None
        return sum(self.log_probs)

    @property
    def avg_log_prob(self) -> float | None:
        """Length-normalized (mean) log-probability.

        Returns ``None`` if log_probs is not available or if the candidate
        has zero tokens.
        """
        total = self.total_log_prob
        if total is None or self.num_tokens == 0:
            return None
        return total / self.num_tokens

    @property
    def perplexity(self) -> float | None:
        """Perplexity of the generated text under the model.

        Defined as ``exp(-avg_log_prob)``.  Lower is better (more fluent).
        Returns ``None`` if log_probs is not available.
        """
        avg = self.avg_log_prob
        if avg is None:
            return None
        return math.exp(-avg)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        text_preview = self.text[:80] + "..." if len(self.text) > 80 else self.text
        return (
            f"Candidate(text={text_preview!r}, "
            f"num_tokens={self.num_tokens}, "
            f"reward={self.reward})"
        )

    def __len__(self) -> int:
        return self.num_tokens
