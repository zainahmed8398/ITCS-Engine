"""
LLM-as-judge verifier.

Asks the *same* model to evaluate its own output and produce a numeric
quality score.  More expensive than :class:`LogProbVerifier` (requires
an extra generation call per candidate) but captures semantic
correctness rather than just fluency.
"""

from __future__ import annotations

import re

from itcs.candidate import Candidate
from itcs.inference_engine import InferenceEngine
from itcs.verifiers.base import Verifier

_DEFAULT_EVAL_TEMPLATE = """\
You are an expert evaluator.  Rate the quality of the following response \
to the given prompt on a scale of 1 to 10, where 1 is completely wrong \
and 10 is perfect.

Prompt:
{prompt}

Response:
{response}

Provide ONLY a single integer score between 1 and 10.  Do not explain.
Score: """


class SelfJudgeVerifier(Verifier):
    """Scores candidates by asking the model to judge its own output.

    The verifier constructs an evaluation prompt, generates a short
    response, and parses a numeric score from it.

    Args:
        engine: The inference engine used for the judging call.
        eval_prompt_template: A format string with ``{prompt}`` and
            ``{response}`` placeholders.  Defaults to a generic
            evaluation template.
        max_new_tokens: Maximum tokens for the judge response.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        eval_prompt_template: str | None = None,
        max_new_tokens: int = 16,
    ) -> None:
        self.engine = engine
        self.template = eval_prompt_template or _DEFAULT_EVAL_TEMPLATE
        self.max_new_tokens = max_new_tokens

    def verify(self, candidate: Candidate) -> float:
        """Generate a self-judgement and return a normalized score in [0, 1]."""
        eval_prompt = self.template.format(
            prompt=candidate.prompt,
            response=candidate.text,
        )
        response = self.engine.chat(eval_prompt, max_new_tokens=self.max_new_tokens)
        return self._extract_score(response)

    @staticmethod
    def _extract_score(response: str) -> float:
        """Parse a numeric score from the judge response.

        Looks for an integer 1–10 and normalizes to [0, 1].  If parsing
        fails, returns 0.5 (neutral).
        """
        # Try to find a standalone integer 1-10
        matches = re.findall(r"\b(\d{1,2})\b", response)
        for m in reversed(matches):  # prefer the last number
            val = int(m)
            if 1 <= val <= 10:
                return val / 10.0
        return 0.5  # fallback

    def __repr__(self) -> str:
        return "SelfJudgeVerifier()"
