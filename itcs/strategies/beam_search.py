"""
Step-level Beam Search strategy.

Unlike HuggingFace's built-in token-level beam search, this operates at
the *reasoning step* level: each "step" is a chunk of text (delimited
by newlines or a custom delimiter).  At each step, the strategy expands
every active beam with multiple continuations, scores the partial
sequences with a verifier, and prunes to the top ``beam_width`` beams.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any

from itcs.candidate import Candidate
from itcs.inference_engine import InferenceEngine
from itcs.strategies.base import Strategy, StrategyResult
from itcs.verifiers.base import Verifier

logger = logging.getLogger(__name__)


@dataclass
class _Beam:
    """Internal representation of a single beam during search."""

    text: str                           # accumulated generated text so far
    steps: list[str]                    # individual reasoning steps
    score: float = 0.0                  # cumulative verifier score
    finished: bool = False              # whether this beam hit EOS / max steps

    def as_candidate(self, prompt: str) -> Candidate:
        """Convert this beam to a :class:`Candidate`."""
        return Candidate(
            text=self.text,
            prompt=prompt,
            tokens=[],
            log_probs=None,
            reward=self.score,
            metadata={"steps": list(self.steps), "finished": self.finished},
        )


class BeamSearch(Strategy):
    """Step-level beam search with verifier-guided scoring.

    Algorithm:
        1. Start with a single empty beam.
        2. At each step:
           a. For each active beam, generate ``num_expansions``
              single-step continuations.
           b. Form new beams by appending each continuation.
           c. Score every new beam with the verifier.
           d. Keep the top ``beam_width`` beams.
        3. Repeat for up to ``max_steps`` steps (or until all beams
           finish).
        4. Return the highest-scoring completed beam.

    Args:
        engine: The inference engine.
        verifier: Verifier for scoring partial / complete sequences.
        beam_width: Number of beams to keep after pruning each step.
        num_expansions: Continuations to generate per beam per step.
        max_steps: Maximum number of reasoning steps.
        step_delimiter: Delimiter that separates reasoning steps.
            Defaults to ``"\\n"``.
        max_tokens_per_step: Token budget for each single-step
            generation.
        temperature: Sampling temperature for step generation.
        top_p: Nucleus-sampling threshold.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        verifier: Verifier,
        beam_width: int = 3,
        num_expansions: int = 3,
        max_steps: int = 10,
        step_delimiter: str = "\n",
        max_tokens_per_step: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> None:
        self.engine = engine
        self.verifier = verifier
        self.beam_width = beam_width
        self.num_expansions = num_expansions
        self.max_steps = max_steps
        self.step_delimiter = step_delimiter
        self.max_tokens_per_step = max_tokens_per_step
        self.temperature = temperature
        self.top_p = top_p

    def run(self, prompt: str, **kwargs: Any) -> StrategyResult:
        """Run step-level beam search on *prompt*.

        Returns:
            :class:`StrategyResult` with the best beam as ``answer``.
            ``metadata`` includes ``total_steps``,
            ``beams_explored``, and ``pruned``.
        """
        beam_width = kwargs.get("beam_width", self.beam_width)
        num_expansions = kwargs.get("num_expansions", self.num_expansions)
        max_steps = kwargs.get("max_steps", self.max_steps)

        # Initialize with a single empty beam
        active_beams: list[_Beam] = [_Beam(text="", steps=[])]
        finished_beams: list[_Beam] = []
        total_explored = 0
        total_pruned = 0

        for step_idx in range(max_steps):
            if not active_beams:
                break

            logger.info(
                "BeamSearch step %d/%d: %d active beams",
                step_idx + 1,
                max_steps,
                len(active_beams),
            )

            new_beams: list[_Beam] = []

            for beam in active_beams:
                # Build context: prompt + accumulated text so far
                context = prompt + beam.text

                # Generate multiple single-step continuations
                continuations = self.engine.generate(
                    context,
                    n=num_expansions,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_new_tokens=self.max_tokens_per_step,
                    stop_sequences=[self.step_delimiter],
                )

                for cont in continuations:
                    total_explored += 1
                    step_text = cont.text.strip()

                    if not step_text:
                        continue

                    # Create a new beam with this continuation appended
                    new_text = beam.text + step_text + self.step_delimiter
                    new_steps = beam.steps + [step_text]

                    new_beam = _Beam(
                        text=new_text,
                        steps=new_steps,
                        score=0.0,
                        finished=False,
                    )

                    # Check if the continuation signals completion
                    # (e.g. very short, repeated, or contains EOS markers)
                    if self._is_terminal(step_text, new_steps):
                        new_beam.finished = True

                    new_beams.append(new_beam)

            if not new_beams:
                break

            # Score all new beams with the verifier
            temp_candidates = [b.as_candidate(prompt) for b in new_beams]
            rewards = self.verifier.verify_batch(temp_candidates)
            for beam, reward in zip(new_beams, rewards):
                beam.score = reward

            # Separate finished and active beams
            for beam in new_beams:
                if beam.finished:
                    finished_beams.append(beam)

            still_active = [b for b in new_beams if not b.finished]

            # Prune to top beam_width
            still_active.sort(key=lambda b: b.score, reverse=True)
            pruned_count = max(0, len(still_active) - beam_width)
            total_pruned += pruned_count
            active_beams = still_active[:beam_width]

        # Include any remaining active beams as finished
        finished_beams.extend(active_beams)

        if not finished_beams:
            logger.warning("BeamSearch: no beams produced any output.")
            return StrategyResult(
                answer="",
                candidates=[],
                metadata={"total_steps": 0, "beams_explored": 0, "pruned": 0},
            )

        # Final scoring of finished beams
        final_candidates = [b.as_candidate(prompt) for b in finished_beams]
        final_rewards = self.verifier.verify_batch(final_candidates)
        for cand, reward in zip(final_candidates, final_rewards):
            cand.reward = reward

        # Sort by reward (best first)
        final_candidates.sort(
            key=lambda c: c.reward or float("-inf"), reverse=True
        )

        best = final_candidates[0]
        logger.info(
            "BeamSearch: done. best reward=%.4f  explored=%d  pruned=%d",
            best.reward or 0.0,
            total_explored,
            total_pruned,
        )

        return StrategyResult(
            answer=best.text,
            candidates=final_candidates,
            metadata={
                "total_steps": min(step_idx + 1, max_steps) if active_beams or finished_beams else 0,
                "beams_explored": total_explored,
                "pruned": total_pruned,
                "num_finished": len(finished_beams),
            },
        )

    def _is_terminal(self, step_text: str, all_steps: list[str]) -> bool:
        """Heuristic check for whether a beam should stop expanding."""
        # Stop if the step is very short (likely just a final answer)
        if len(step_text.split()) <= 2 and len(all_steps) > 1:
            return True
        # Stop if we detect repetition (last step == previous step)
        if len(all_steps) >= 2 and all_steps[-1] == all_steps[-2]:
            return True
        return False

    def __repr__(self) -> str:
        return (
            f"BeamSearch(beam_width={self.beam_width}, "
            f"num_expansions={self.num_expansions}, "
            f"max_steps={self.max_steps})"
        )
