"""
Answer extraction utilities.

Provides helpers to pull final answers out of free-form chain-of-thought
text.  Used primarily by :class:`SelfConsistency` but available for any
downstream consumer.
"""

from __future__ import annotations

import re
import unicodedata


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def extract_answer(text: str, pattern: str) -> str | None:
    """Extract an answer from *text* using a regex *pattern*.

    The pattern **must** contain exactly one capturing group whose match
    is returned.  If the pattern matches multiple times, the **last**
    match is used (the final answer typically appears at the end).

    Args:
        text: The full generated text to search.
        pattern: A regex pattern with one capturing group.

    Returns:
        The captured string, or ``None`` if no match is found.
    """
    matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
    if not matches:
        return None
    raw = matches[-1]
    return raw.strip()


def extract_boxed(text: str) -> str | None:
    r"""Extract the content of the last ``\boxed{...}`` in *text*.

    Handles nested braces correctly (e.g. ``\boxed{\frac{1}{2}}``).

    Args:
        text: LaTeX-style text.

    Returns:
        The content inside ``\boxed{}``, or ``None`` if not found.
    """
    # Find the last occurrence of \boxed{
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None

    # Walk forward from the opening brace, counting depth
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1

    if depth != 0:
        return None  # unbalanced braces

    return text[start : pos - 1].strip()


def extract_last_number(text: str) -> str | None:
    """Extract the last numeric value from *text*.

    Recognizes integers, decimals, and negative numbers.  Commas inside
    numbers (e.g. ``1,234.56``) are stripped.

    Args:
        text: Any text that may contain numbers.

    Returns:
        The last number as a string, or ``None`` if none found.
    """
    # Match integers, decimals, negatives, and numbers with commas.
    # Require digits after the decimal point to avoid matching "42." as a number.
    pattern = r"-?\d[\d,]*(?:\.\d+)?"
    matches = re.findall(pattern, text)
    if not matches:
        return None
    # Remove commas from the matched number
    return matches[-1].replace(",", "")


def normalize_answer(answer: str) -> str:
    """Normalize an answer string for comparison.

    Applies:
    - Unicode NFKC normalization
    - Lowercasing
    - Whitespace collapsing
    - Stripping leading/trailing whitespace and punctuation
    """
    # Unicode normalize
    answer = unicodedata.normalize("NFKC", answer)
    # Lowercase
    answer = answer.lower()
    # Collapse whitespace
    answer = re.sub(r"\s+", " ", answer)
    # Strip
    answer = answer.strip()
    # Strip trailing punctuation (periods, commas, etc.) but keep
    # mathematical symbols
    answer = answer.rstrip(".,;:!?")
    return answer
