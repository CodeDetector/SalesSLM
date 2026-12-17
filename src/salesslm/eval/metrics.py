"""Per-answer metrics: accuracy, faithfulness, citation validity and retrieval recall."""

from __future__ import annotations

import re

from ..inference.prompting import REFUSAL

_NUMBER = re.compile(r"(?<![\w.])[-±]?\d+(?:[.,]\d+)*")
_CITATION = re.compile(r"\[(\d+)\]")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("–", "-").replace("—", "-")).strip()


def is_refusal(answer: str) -> bool:
    a = normalise(answer)
    return normalise(REFUSAL).rstrip(".") in a or "not in the catalogue" in a


def accuracy(answer: str, item: dict) -> bool:
    """Answerable: every expected fact appears (any listed alternative) and the model did not
    refuse. Unanswerable: the model refused."""
    if not item["answerable"]:
        return is_refusal(answer)
    if is_refusal(answer):
        return False
    a = normalise(answer)
    return all(any(normalise(alt) in a for alt in group) for group in item["must_include"])


def numbers_in(text: str) -> list[str]:
    # citation markers like [2] are not claims
    text = _CITATION.sub(" ", text)
    return [n.lstrip("±-").replace(",", "") for n in _NUMBER.findall(text)]


def faithfulness(answer: str, context: str) -> float | None:
    """Share of numbers in the answer that also appear in the retrieved excerpts. Spec
    answers live or die on numbers, so an ungrounded number is the hallucination that
    matters most. None when the answer states no numbers."""
    claimed = numbers_in(answer)
    if not claimed:
        return None
    available = set(numbers_in(context))
    return sum(n in available for n in claimed) / len(claimed)


def citations_valid(answer: str, n_hits: int) -> bool:
    cited = [int(c) for c in _CITATION.findall(answer)]
    return all(1 <= c <= n_hits for c in cited)


def retrieval_recall(hit_products: list[str], expected: list[str]) -> float | None:
    if not expected:
        return None
    return sum(p in hit_products for p in expected) / len(expected)
