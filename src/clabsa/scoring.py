"""Exact-tuple micro scoring on the pinned M-ABSA parsed representation.

Protocol B caps each tuple's matches at the smaller of its predicted and
gold multiplicities within a review. Historical Protocol A credits each
prediction whose tuple occurs anywhere in that review's gold list.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from . import constants as C

Target = tuple[str, ...]
DEFAULT_PROTOCOL = "B"


def add_protocol_argument(parser) -> None:
    parser.add_argument(
        "--protocol", choices=("A", "B"), default=DEFAULT_PROTOCOL,
        help="B: capped one-to-one matching (default); A: historical membership matching",
    )


def extract_spans_extraction(
    task: str,
    seq: str,
    *,
    correct_empty_tasd: bool = True,
) -> list[Target]:
    """Parse the evaluator's extraction format.

    The default uses the reported experiment convention: blank TASD strings
    contain zero tuples. Set ``correct_empty_tasd=False`` for the upstream
    empty-string sensitivity analysis. Malformed chunks may parse to the
    same all-empty tuple on both sides and receive match credit.
    """
    if task not in ("uabsa", "aope", "tasd", "aste"):
        raise ValueError(f"unknown task {task!r}; expected one of {C.TASKS}")

    text = seq or ""
    if task == "uabsa" and text.lower() == "none":
        return []
    if correct_empty_tasd and task == "tasd" and not text.strip():
        return []

    targets: list[Target] = []
    for chunk in text.split("; "):
        body = chunk[1:-1]
        if task in ("uabsa", "aope"):
            try:
                first, second = body.split(", ")
            except ValueError:
                first, second = "", ""
            targets.append((first, second))
        else:
            try:
                first, second, third = body.split(", ")
            except ValueError:
                first, second, third = "", "", ""
            targets.append((first, second, third))
    return targets


def compute_f1_scores(
    predictions: Sequence[Sequence[Target]],
    gold: Sequence[Sequence[Target]],
    *,
    protocol: str = DEFAULT_PROTOCOL,
) -> dict[str, float]:
    """Micro precision, recall and F1 over exact parsed tuples."""
    if protocol not in ("A", "B"):
        raise ValueError(f"unknown scoring protocol {protocol!r}")
    if len(predictions) != len(gold):
        raise ValueError(
            f"{len(predictions)} prediction groups for {len(gold)} gold groups"
        )

    true_positive = 0
    n_predicted = 0
    n_gold = 0

    for predicted, reference in zip(predictions, gold):
        n_gold += len(reference)
        n_predicted += len(predicted)
        if protocol == "B":
            true_positive += sum((Counter(predicted) & Counter(reference)).values())
        else:
            true_positive += sum(target in reference for target in predicted)

    precision = true_positive / n_predicted if n_predicted else 0.0
    recall = true_positive / n_gold if n_gold else 0.0
    if precision or recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def score_strings(
    predictions: Iterable[str],
    gold: Iterable[str],
    task: str,
    *,
    correct_empty_tasd: bool = True,
    protocol: str = DEFAULT_PROTOCOL,
) -> dict[str, float]:
    """Score exact tuples using the reported blank-TASD convention."""
    predicted_groups = [
        extract_spans_extraction(
            task, text, correct_empty_tasd=correct_empty_tasd
        )
        for text in predictions
    ]
    gold_groups = [extract_spans_extraction(task, text,
                  correct_empty_tasd=correct_empty_tasd) for text in gold]
    return compute_f1_scores(predicted_groups, gold_groups, protocol=protocol)


def to_percentage(scores: dict[str, float]) -> dict[str, float]:
    """Rescale a metric dict onto the 0-100 range used in the paper."""
    return {
        "precision": 100.0 * scores["precision"],
        "recall": 100.0 * scores["recall"],
        "f1": 100.0 * scores["f1"],
    }


def mean_f1(per_group: Sequence[dict[str, float]]) -> float:
    """Unweighted mean of group F1 scores, in percent.

    Every reported headline number is an average of per-group F1 values rather
    than a pooled micro-F1, so a language with more sentences does not dominate.
    """
    if not per_group:
        raise ValueError("no groups to average")
    return sum(group["f1"] for group in per_group) / len(per_group)
