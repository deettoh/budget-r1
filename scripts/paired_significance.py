"""Paired significance tests between two val_only dumps."""

import argparse
import importlib.util
import json
import os
from dataclasses import dataclass
from math import comb
from typing import Callable

import numpy as np

# load qa_metrics by path because verl/__init__ imports torch
_CES_SPEC = importlib.util.spec_from_file_location(
    "qa_metrics",
    os.path.join(
        os.path.dirname(__file__), "..", "verl", "utils",
        "reward_score", "qa_metrics.py"),
)
_qa_metrics = importlib.util.module_from_spec(_CES_SPEC)
_CES_SPEC.loader.exec_module(_qa_metrics)
cost_efficiency_score = _qa_metrics.cost_efficiency_score

# by path because tests load this file without scripts/ on sys.path
_AB_SPEC = importlib.util.spec_from_file_location(
    "analyze_baselines",
    os.path.join(os.path.dirname(__file__), "analyze_baselines.py"),
)
_analyze_baselines = importlib.util.module_from_spec(_AB_SPEC)
_AB_SPEC.loader.exec_module(_analyze_baselines)
_drop_selection = _analyze_baselines.drop_selection
_SELECTION_SIZE = _analyze_baselines.SELECTION_SIZE

_N_RESAMPLES = 10000
_SEED = 42
_ALPHA = 0.05
_METRICS = ("em", "f1", "mrc", "ttc")

Metric = Callable[[dict], float]


@dataclass(frozen=True)
class BootstrapResult:
    """One paired bootstrap comparison."""

    diff: float
    lo: float
    hi: float

    @property
    def is_significant(self) -> bool:
        """Return True when the CI excludes zero."""
        return self.lo > 0.0 or self.hi < 0.0


@dataclass(frozen=True)
class McNemarResult:
    """Discordant pair counts and the exact two-sided p-value."""

    b: int
    c: int
    p_value: float
    alpha: float = _ALPHA

    @property
    def is_significant(self) -> bool:
        """Return True when p falls below alpha."""
        return self.p_value < self.alpha


def _key(record: dict) -> tuple:
    """Return the (data_source, index) pairing key for one record."""
    if "index" not in record:
        raise ValueError(
            "record has no 'index'; the run needs "
            "trainer.dump_val_text=true to emit it"
        )
    return (record.get("data_source", "unknown"), int(record["index"]))


def _index_by_key(records: list[dict]) -> dict:
    """Key records by (data_source, index) and raise on a duplicate."""
    keyed: dict = {}
    for record in records:
        key = _key(record)
        if key in keyed:
            raise ValueError(f"duplicate pairing key {key}")
        keyed[key] = record
    return keyed


def align_dumps(
    dump_a: list[dict], dump_b: list[dict]
) -> tuple[list[dict], list[dict]]:
    """Return both dumps cut to shared keys in dump_a order."""
    keyed_a = _index_by_key(dump_a)
    keyed_b = _index_by_key(dump_b)
    shared = [key for key in keyed_a if key in keyed_b]
    return (
        [keyed_a[key] for key in shared],
        [keyed_b[key] for key in shared],
    )


def align_held_out(
    dump_a: list[dict], dump_b: list[dict], selection_size: int
) -> tuple[list[dict], list[dict]]:
    """Return both dumps aligned without dump_a's selection keys.

    Args:
        dump_a: Records of the first condition in dump order.
        dump_b: Records of the second condition.
        selection_size: Count of leading dump_a records used for
            checkpoint selection.

    Returns:
        Both dumps trimmed to shared held-out keys in dump_a order.

    Raises:
        ValueError: Negative selection size, one covering all of
            dump_a, a record without an index, or a duplicate pairing
            key.
    """
    held_a = _drop_selection(dump_a, selection_size)
    selected = {_key(r) for r in dump_a[:selection_size]}
    held_b = [r for r in dump_b if _key(r) not in selected]
    return align_dumps(held_a, held_b)


def to_columns(records: list[dict]) -> dict:
    """Return the metric columns as float arrays.

    Args:
        records: Per-sample records from one val_only dump.

    Returns:
        One array per metric, where mrc aliases valid_search_calls and
        ttc sums the generated and retrieved token fields.
    """
    return {
        "em": np.array([float(r["em"]) for r in records]),
        "f1": np.array([float(r["f1"]) for r in records]),
        "mrc": np.array(
            [float(r["valid_search_calls"]) for r in records]
        ),
        "ttc": np.array(
            [
                float(r["generated_tokens"] + r["retrieved_tokens"])
                for r in records
            ]
        ),
    }


def mean_of(field: str) -> Metric:
    """Return a metric taking the mean of one column."""

    def metric(columns: dict) -> float:
        return float(columns[field].mean())

    return metric


def ces_of(columns: dict) -> float:
    """Return CES over a column set as a ratio of the two means.

    Args:
        columns: Metric arrays from to_columns.

    Returns:
        mean_f1 * 1000 / mean_ttc, as _validate computes it. A mean of
        per-question CES would let low-TTC rollouts dominate.
    """
    return cost_efficiency_score(
        float(columns["f1"].mean()), float(columns["ttc"].mean())
    )


def paired_bootstrap_ci(
    records_a: list[dict],
    records_b: list[dict],
    metric: Metric,
    n_resamples: int = _N_RESAMPLES,
    seed: int = _SEED,
    alpha: float = _ALPHA,
) -> BootstrapResult:
    """Return the a-minus-b difference with a paired bootstrap CI.

    Args:
        records_a: Records for the first condition.
        records_b: Records for the second, aligned to records_a.
        metric: Reducer mapping a column set to one scalar.
        n_resamples: Bootstrap resample count.
        seed: Seed for the resampling generator.
        alpha: Two-sided significance level for the interval.

    Returns:
        The observed difference and its CI bounds. Each resample
        applies one index draw to both conditions, so the test is
        paired.

    Raises:
        ValueError: Inputs of unequal length or empty inputs.
    """
    if len(records_a) != len(records_b):
        raise ValueError(
            f"unpaired inputs: {len(records_a)} vs {len(records_b)}"
        )
    if not records_a:
        raise ValueError("no paired records to compare")

    cols_a = to_columns(records_a)
    cols_b = to_columns(records_b)
    observed = metric(cols_a) - metric(cols_b)

    rng = np.random.default_rng(seed)
    size = len(records_a)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        draw = rng.integers(0, size, size)
        resampled_a = {k: v[draw] for k, v in cols_a.items()}
        resampled_b = {k: v[draw] for k, v in cols_b.items()}
        diffs[i] = metric(resampled_a) - metric(resampled_b)

    lo, hi = np.percentile(
        diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )
    return BootstrapResult(float(observed), float(lo), float(hi))


def mcnemar(
    records_a: list[dict],
    records_b: list[dict],
    field: str = "em",
    alpha: float = _ALPHA,
) -> McNemarResult:
    """Return McNemar's exact test on a binary field.

    Args:
        records_a: Records for the first condition.
        records_b: Records for the second, aligned to records_a.
        field: Binary field to test, 1 counting as a win.
        alpha: Significance level for the verdict.

    Returns:
        The discordant-pair counts and the exact p-value. Agreements
        don't carry information about which side is better, so the
        binomial uses only the discordant pairs.

    Raises:
        ValueError: Inputs of unequal length.
    """
    if len(records_a) != len(records_b):
        raise ValueError(
            f"unpaired inputs: {len(records_a)} vs {len(records_b)}"
        )

    wins = sum(
        1
        for ra, rb in zip(records_a, records_b)
        if float(ra[field]) > float(rb[field])
    )
    losses = sum(
        1
        for ra, rb in zip(records_a, records_b)
        if float(ra[field]) < float(rb[field])
    )

    total = wins + losses
    if total == 0:
        return McNemarResult(wins, losses, 1.0, alpha)

    tail = sum(
        comb(total, i) for i in range(min(wins, losses) + 1)
    )
    p_value = min(1.0, 2.0 * tail * 0.5 ** total)
    return McNemarResult(wins, losses, p_value, alpha)


# needs trainer.dump_val_text=true, which writes extra_info.index
def load_dump(path: str) -> list[dict]:
    """Return the per-sample records of a val_only dump.

    Args:
        path: Path to the dump written by trainer.dump_val_text.

    Returns:
        The decoded record list.

    Raises:
        ValueError: The file parses but is not a list of records.
    """
    with open(path) as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"{path} is not a list of records")
    return records


def compare(
    records_a: list[dict],
    records_b: list[dict],
    n_resamples: int = _N_RESAMPLES,
    seed: int = _SEED,
    alpha: float = _ALPHA,
) -> dict:
    """Return every metric CI plus McNemar for one aligned pair.

    Args:
        records_a: Records for the first condition.
        records_b: Records for the second, aligned to records_a.
        n_resamples: Bootstrap resample count.
        seed: Seed for the resampling generator.
        alpha: Two-sided level for every interval and verdict.

    Returns:
        One key per name in _METRICS, plus ces and mcnemar_em.
    """
    results = {
        name: paired_bootstrap_ci(
            records_a, records_b, mean_of(name), n_resamples, seed,
            alpha,
        )
        for name in _METRICS
    }
    results["ces"] = paired_bootstrap_ci(
        records_a, records_b, ces_of, n_resamples, seed, alpha
    )
    results["mcnemar_em"] = mcnemar(
        records_a, records_b, alpha=alpha
    )
    return results


def _print_report(
    label_a: str, label_b: str, n: int, results: dict
) -> None:
    """Print the comparison table for one pair of conditions."""
    level = f"{100 * (1 - results['mcnemar_em'].alpha):.2f}% CI"
    print(f"\n=== {label_a} vs {label_b}  (n={n} paired) ===")
    print(f"{'metric':<8}{'diff':>12}  {level:>26}  verdict")
    for name in (*_METRICS, "ces"):
        r = results[name]
        ci = f"[{r.lo:+.4f}, {r.hi:+.4f}]"
        verdict = "SIG" if r.is_significant else "n.s."
        print(f"{name:<8}{r.diff:>+12.4f}  {ci:>26}  {verdict}")

    m = results["mcnemar_em"]
    verdict = "SIG" if m.is_significant else "n.s."
    print(
        f"mcnemar em: b={m.b} c={m.c} p={m.p_value:.5f}  {verdict}"
        f"   (b = {label_a} right / {label_b} wrong)"
    )


def main() -> None:
    """Run the paired comparison between two dumps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump_a", required=True)
    parser.add_argument("--dump_b", required=True)
    parser.add_argument("--label_a", default="A")
    parser.add_argument("--label_b", default="B")
    parser.add_argument("--n_resamples", type=int, default=_N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=_SEED)
    # for Bonferroni over k comparisons, pass --alpha 0.05/k
    parser.add_argument("--alpha", type=float, default=_ALPHA)
    parser.add_argument(
        "--selection_size", type=int, default=_SELECTION_SIZE,
        help="leading dump_a records to drop (0 keeps the whole dump)",
    )
    args = parser.parse_args()

    records_a, records_b = align_held_out(
        load_dump(args.dump_a), load_dump(args.dump_b),
        args.selection_size,
    )
    if not records_a:
        raise ValueError(
            "no shared (data_source, index) keys; check both runs "
            "used the same val draw and dump_val_text=true"
        )

    results = compare(
        records_a, records_b, args.n_resamples, args.seed, args.alpha
    )
    _print_report(
        args.label_a, args.label_b, len(records_a), results
    )


if __name__ == "__main__":
    main()
