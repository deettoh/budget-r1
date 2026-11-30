"""SQuAD-style answer normalization, EM and F1, plus the CES ratio."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, Mapping, TypedDict, Union


_ARTICLES = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)
_PUNCTUATION = set(string.punctuation)

GoldAnswers = Union[str, Iterable[str], Mapping[str, object], None]


class QAMetrics(TypedDict):
    """Answer scores of one rollout."""

    em: float
    f1: float
    has_answer: bool


def normalize_answer(text: str) -> str:
    """Lowercase and drop articles, punctuation and extra whitespace."""
    text = text.lower()
    text = _ARTICLES.sub(" ", text)
    text = "".join(ch for ch in text if ch not in _PUNCTUATION)
    return " ".join(text.split())


def extract_solution(solution_str: str) -> str | None:
    """Return the last ``<answer>...</answer>`` span, or None.

    Args:
        solution_str: Decoded prompt and response.

    Returns:
        Text of the last span, or None with fewer than two spans,
        since the prompt holds one example span.
    """
    matches = list(_ANSWER_TAG.finditer(solution_str))
    if len(matches) <= 1:
        return None
    return matches[-1].group(1).strip()


def _as_gold_list(ground_truth: GoldAnswers) -> list[str]:
    """Coerce the ground-truth field into a list of strings."""
    if isinstance(ground_truth, dict):
        target = ground_truth.get("target", "")
    else:
        target = ground_truth
    if target is None:
        return []
    if isinstance(target, str):
        return [target]
    if isinstance(target, Iterable):
        return [str(t) for t in target]
    return [str(target)]


def em_score(prediction: str, golden_answers: GoldAnswers) -> float:
    """Return 1.0 iff any normalized gold matches the prediction."""
    norm_pred = normalize_answer(prediction)
    for gold in _as_gold_list(golden_answers):
        if normalize_answer(gold) == norm_pred:
            return 1.0
    return 0.0


def _f1_single_gold(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    """Return token F1 for one gold answer, 1.0 if both are empty."""
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def f1_score(prediction: str, golden_answers: GoldAnswers) -> float:
    """Return max token-level F1 across the gold answer strings."""
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for gold in _as_gold_list(golden_answers):
        gold_tokens = normalize_answer(gold).split()
        score = _f1_single_gold(pred_tokens, gold_tokens)
        if score > best:
            best = score
    return best


def compute_qa_metrics(
    solution_str: str, ground_truth: GoldAnswers
) -> QAMetrics:
    """Return {em, f1, has_answer} for a single rollout output.

    Args:
        solution_str: Decoded prompt and response.
        ground_truth: Gold answer field of the record.

    Returns:
        Scores with em and f1 at 0 and has_answer False when no
        answer span parses.
    """
    answer = extract_solution(solution_str)
    if answer is None:
        return {"em": 0.0, "f1": 0.0, "has_answer": False}
    return {
        "em": em_score(answer, ground_truth),
        "f1": f1_score(answer, ground_truth),
        "has_answer": True,
    }


def cost_efficiency_score(f1: float, total_token_cost: float) -> float:
    """Return CES = F1 * 1000 / TTC, or 0 when TTC <= 0."""
    if total_token_cost <= 0:
        return 0.0
    return float(f1) * 1000.0 / float(total_token_cost)
