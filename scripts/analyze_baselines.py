"""Summarize val_only per-sample dumps into the thesis metric table."""

import argparse
import importlib.util
import json
import os
from typing import Sequence, TypeVar

T = TypeVar("T")

# load qa_metrics by path because verl/__init__ imports torch
_QA_SPEC = importlib.util.spec_from_file_location(
    "qa_metrics",
    os.path.join(
        os.path.dirname(__file__), "..", "verl", "utils",
        "reward_score", "qa_metrics.py"),
)
if _QA_SPEC is None or _QA_SPEC.loader is None:
    raise ImportError("cannot load verl/utils/reward_score/qa_metrics.py")
_qa_metrics = importlib.util.module_from_spec(_QA_SPEC)
_QA_SPEC.loader.exec_module(_qa_metrics)
cost_efficiency_score = _qa_metrics.cost_efficiency_score

_MRC_CAP = 4  # bucket 4+ together in the call distribution
# equals data.val_data_num in the training scripts
SELECTION_SIZE = 256


def drop_selection(records: list[T], selection_size: int) -> list[T]:
    """Return the records after the first selection_size records.

    Args:
        records: Per-sample eval records in dump order.
        selection_size: Count of leading records used for checkpoint
            selection.

    Returns:
        Held-out records in dump order.

    Raises:
        ValueError: Negative selection size or one covering every
            record.
    """
    if selection_size < 0 or len(records) <= selection_size:
        raise ValueError(
            f"selection size {selection_size} unusable for "
            f"{len(records)} records"
        )
    return records[selection_size:]


def _mean(values: Sequence[float]) -> float:
    """Return the mean, or 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def compute_metrics(records: list) -> dict:
    """Return the aggregate metric dict for one set of samples.

    Args:
        records: Per-sample eval records for one group.

    Returns:
        Counts, EM, F1, has_answer, MRC with its call distribution,
        TTC and CES.

    Raises:
        ValueError: If records is empty.
    """
    if not records:
        raise ValueError("no records to summarize")
    f1 = _mean([r["f1"] for r in records])
    ttc = _mean(
        [r["generated_tokens"] + r["retrieved_tokens"] for r in records]
    )
    dist = {k: 0 for k in range(_MRC_CAP + 1)}
    for r in records:
        dist[min(int(r["valid_search_calls"]), _MRC_CAP)] += 1
    return {
        "n": len(records),
        "em": _mean([r["em"] for r in records]),
        "f1": f1,
        "has_answer": _mean([r["has_answer"] for r in records]),
        "mrc": _mean([r["valid_search_calls"] for r in records]),
        "ttc": ttc,
        "ces": cost_efficiency_score(f1, ttc),
        "mrc_dist": dist,
    }


def _format_row(label: str, m: dict) -> str:
    """Return one fixed-width table row for a metric dict."""
    dist = "/".join(str(m["mrc_dist"][k]) for k in range(_MRC_CAP + 1))
    return (
        f"{label:<22} {m['n']:>4} {m['em']:>6.3f} {m['f1']:>6.3f} "
        f"{m['has_answer']:>6.3f} {m['mrc']:>6.3f} {m['ttc']:>8.1f} "
        f"{m['ces']:>6.3f}  {dist}"
    )


def _by_source(records: list) -> dict:
    """Return records grouped by their data_source field."""
    groups: dict = {}
    for r in records:
        groups.setdefault(r["data_source"], []).append(r)
    return groups


def main() -> None:
    """Print the thesis metric table from the dump files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", nargs="+", required=True,
        help="label=path entries for each condition dump",
    )
    parser.add_argument("--per_source", action="store_true")
    parser.add_argument(
        "--selection_size", type=int, default=SELECTION_SIZE,
        help="leading records to drop (0 keeps the whole dump)",
    )
    args = parser.parse_args()

    header = (
        f"{'condition':<22} {'n':>4} {'EM':>6} {'F1':>6} "
        f"{'hasA':>6} {'MRC':>6} {'TTC':>8} {'CES':>6}  0/1/2/3/4+"
    )
    print(header)
    print("-" * len(header))
    for entry in args.runs:
        label, path = entry.split("=", 1)
        with open(path) as handle:
            records = drop_selection(json.load(handle), args.selection_size)
        print(_format_row(label, compute_metrics(records)))
        if args.per_source:
            for source, group in sorted(_by_source(records).items()):
                print(_format_row(f"  {source}", compute_metrics(group)))


if __name__ == "__main__":
    main()
