"""Comparisons between rows, computed by fabricpc.experiments.

Issue #59 asks that every benchmark go through
``PlannedMultiContrastExperiment``. That runner trains every arm inside one
process and records only the task metric and wall time, while the suite runs
each trial in its own process and records timing, memory, and compute too.
So the suite does the training, and this module hands the finished trials to
the framework's own results class, whose ``contrast_results()`` does the
paired t-tests and effect sizes. The statistics are the framework's, not a
copy of them.

That is only honest if a trial here trains the same model the framework
would. ``arm_for_row`` builds the framework's view of a row, and the tests
check that both give the same accuracy for the same seed.
"""

import functools
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from fabricpc.bench.ci import paired_ci95
from fabricpc.bench.manifest import SCHEMA_VERSION, trial_files
from fabricpc.bench.registry import BenchmarkRow, Comparison
from fabricpc.bench.runner import _TRAINER_ALGORITHM
from fabricpc.bench.stats import default_margin, hedges_gz, holm, tost_paired
from fabricpc.bench.summary import load_trials, settled_fraction
from fabricpc.experiments import ExperimentArm, PlannedMultiContrastResults
from fabricpc.experiments.ab_experiment import TrialResult as ArmTrial
from fabricpc.training import evaluate, train

MIN_TRIALS = 2


def arm_for_row(
    row: BenchmarkRow, *, steps_per_epoch: int, num_epochs: Optional[float] = None
) -> ExperimentArm:
    """The row as an arm of PlannedMultiContrastExperiment.

    The framework builds the optimizer before it sees a loader, so the caller
    says how many batches an epoch has; the learning-rate schedule needs it.
    """
    algorithm = _TRAINER_ALGORITHM[row.algorithm]
    epochs = num_epochs if num_epochs is not None else row.train_config["num_epochs"]
    return ExperimentArm(
        name=row.id,
        model_factory=row.model_factory,
        train_fn=functools.partial(train, algorithm=algorithm),
        eval_fn=functools.partial(
            evaluate, algorithm=algorithm, metrics=row.metrics_for(algorithm)
        ),
        optimizer=row.optimizer_factory(math.ceil(steps_per_epoch * float(epochs))),
        train_config={**row.train_config, "num_epochs": float(epochs)},
    )


def _good_trials(results_dir, row_id: str):
    row_dir = Path(results_dir) / row_id
    files = trial_files(row_dir)
    if not files:
        raise FileNotFoundError(f"no trial files under {row_dir}")
    trials = [json.loads(p.read_text()) for p in files]
    return [t for t in trials if t.get("status") == "ok"]


def _pair_on_shared_seeds(results_dir, rows: Sequence[str]):
    """Good trials of every row, kept only for seeds that all rows share.

    Returns ``(shared_seeds, trials_by_row, unpaired_by_row)``. Trial i of
    one row and trial i of another are only a pair if they used the same
    seed, so a seed missing from any row (never run, or its trial failed)
    is left out of every row and reported as unpaired.
    """
    by_row = {
        row_id: {t["seed"]: t for t in _good_trials(results_dir, row_id)}
        for row_id in rows
    }
    first = by_row[rows[0]]
    shared = [s for s in first if all(s in by_row[r] for r in rows)]
    unpaired = {
        r: sorted(s for s in by_row[r] if s not in shared)
        for r in rows
        if any(s not in shared for s in by_row[r])
    }
    trials = {r: [by_row[r][s] for s in shared] for r in rows}
    return shared, trials, unpaired


def planned_results(
    results_dir,
    *,
    rows: Sequence[str],
    contrasts: Sequence[Tuple[str, str]],
    metric: str,
) -> PlannedMultiContrastResults:
    """Load finished trials into the framework's results object.

    Pairs on the seeds every row has (see ``_pair_on_shared_seeds``) and
    refuses when fewer than two seeds are shared: unpaired numbers must not
    go into a paired test.
    """
    shared, trials, _ = _pair_on_shared_seeds(results_dir, rows)
    if len(shared) < MIN_TRIALS:
        raise ValueError(
            f"need at least {MIN_TRIALS} seeds that all of {list(rows)} ran "
            f"successfully, found {len(shared)} ({shared})"
        )
    lengths = {
        r: sorted({float(t.get("num_epochs", 0.0)) for t in trials[r]}) for r in rows
    }
    if len({e for es in lengths.values() for e in es}) > 1:
        raise ValueError(
            f"these rows were trained for different numbers of epochs {lengths}; "
            "a paired test only means something between runs of the same length"
        )
    lacking = sorted(
        {r for r in rows for t in trials[r] if metric not in (t.get("metrics") or {})}
    )
    if lacking:
        raise ValueError(
            f"some trials of {lacking} have no {metric!r} (written before that "
            "metric existed?); compare on another metric or rerun them"
        )
    per_arm = {
        row_id: [
            ArmTrial(
                metric_value=float(t["metrics"][metric]),
                train_time=float(t.get("train_time_s", 0.0)),
                all_metrics=dict(t["metrics"]),
            )
            for t in trials[row_id]
        ]
        for row_id in rows
    }
    return PlannedMultiContrastResults(
        arm_names=list(rows),
        contrasts=list(contrasts),
        metric=metric,
        n_trials=len(shared),
        per_arm_trials=per_arm,
        seeds=list(shared),
        total_time=sum(t.train_time for arm in per_arm.values() for t in arm),
        num_epochs=float(trials[rows[0]][0].get("num_epochs", 0.0)),
    )


def _plain(d: dict) -> dict:
    """numpy scalars (the framework returns some) as plain Python values."""
    return {k: v.item() if hasattr(v, "item") else v for k, v in d.items()}


def _with_ci(res: PlannedMultiContrastResults, contrast: dict) -> dict:
    """Add the 95% t interval on the paired difference to one contrast.

    The framework's contrast has the SE of the difference but no interval,
    so we work it out from the same per-seed differences.
    """
    a = res.per_arm_metrics(contrast["arm_a"])
    b = res.per_arm_metrics(contrast["arm_b"])
    low, high = paired_ci95(a, b)
    return {**contrast, "ci95_low": low, "ci95_high": high}


def corrected(contrasts: List[dict]) -> List[dict]:
    """A family's contrasts with Holm-adjusted p-values and Hedges' g_z.

    Rows that score exactly the same on every seed have no spread to test;
    the t-test then gives NaN, so they are written as what they are: a
    difference of 0, p = 1. The framework's d_z is 0 whenever the
    differences have no spread, which reads as "no effect"; a difference
    that is the same non-zero amount on every seed, or a NaN score, has no
    finite effect size, so d_z is NaN there.
    """
    fixed = []
    for c in contrasts:
        c = dict(c)
        mean, se = c["mean_diff"], c["se_diff"]
        if mean == 0 and not se:
            c.update(p_value=1.0, t_statistic=0.0, cohens_d=0.0)
            c["significant_at_05"] = False
        elif math.isnan(mean) or not se:
            c["cohens_d"] = math.nan
        fixed.append(c)
    for c, p in zip(fixed, holm([c["p_value"] for c in fixed])):
        c["p_holm"] = p
        c["significant_holm_05"] = bool(p < 0.05)
        c["effect_size"] = "d_z (paired)"
        c["hedges_gz"] = hedges_gz(c["cohens_d"], n=int(c["n"]))
    return fixed


def _settled_fractions(results_dir, row_ids) -> Dict[str, Optional[float]]:
    """Each row's mean settled fraction over its good trials, or None."""
    out = {}
    for row_id in row_ids:
        stats = settled_fraction(load_trials(results_dir, row_id))
        out[row_id] = stats["mean"] if stats else None
    return out


def _with_equivalence(res, contrast: dict, margin: float) -> dict:
    """Add the paired equivalence test (stats.tost_paired) to one contrast."""
    a = res.per_arm_metrics(contrast["arm_a"])
    b = res.per_arm_metrics(contrast["arm_b"])
    diffs = [x - y for x, y in zip(a, b)]
    return {**contrast, "p_equivalence": tost_paired(diffs, margin=margin)}


def equivalence_corrected(contrasts: List[dict]) -> List[dict]:
    """Holm over the family's equivalence p-values, as for the others."""
    ps = [c["p_equivalence"] for c in contrasts]
    out = []
    for c, p in zip(contrasts, holm(ps)):
        out.append({**c, "p_equivalence_holm": p, "equivalent_holm_05": bool(p < 0.05)})
    return out


def _check_margin(margin: Optional[float]) -> None:
    if margin is not None and not margin >= 0:
        raise ValueError(f"the equivalence margin must be 0 or more, got {margin}")


_METRIC_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def compare_family(
    results_dir,
    comparison: Comparison,
    *,
    metric: str,
    margin: Optional[float] = None,
) -> dict:
    """Run a family's planned contrasts and write ``compare-<family>.json``.

    ``margin`` is the equivalence margin in the metric's units (None: the
    metric's default, stats.default_margin; 0: no equivalence test).
    """
    # The metric name becomes part of a file name, so it must be a plain name
    # (an old result folder could hold something like "../../x").
    if not isinstance(metric, str) or not _METRIC_NAME.fullmatch(metric):
        raise ValueError(f"metric name {metric!r} is not a plain name")
    _check_margin(margin)
    if margin is None:
        margin = default_margin(metric)
    margin = margin or None  # 0 turns the test off
    res = planned_results(
        results_dir,
        rows=comparison.rows,
        contrasts=comparison.contrasts,
        metric=metric,
    )
    out = {
        "schema_version": SCHEMA_VERSION,
        "comparison": comparison.id,
        "metric": metric,
        "seeds": res.seeds,
        "n_trials": res.n_trials,
        "unpaired_seeds": _pair_on_shared_seeds(results_dir, comparison.rows)[2],
        "num_epochs": res.num_epochs,
        # How far each row's settle went (ePC only): an ePC row near 0
        # trained like backprop, so its contrast with backprop says little.
        "settled_fraction": _settled_fractions(results_dir, comparison.rows),
        "equivalence_margin": margin,
        "contrasts": corrected(
            [_with_ci(res, _plain(asdict(c))) for c in res.contrast_results()]
        ),
    }
    if margin is not None:
        out["contrasts"] = equivalence_corrected(
            [_with_equivalence(res, c, margin) for c in out["contrasts"]]
        )
    # The family's own metric keeps the plain name; any other metric gets its
    # own file, so comparing on a second metric never overwrites the first.
    suffix = "" if metric == comparison.metric else f"-{metric}"
    path = Path(results_dir) / f"compare-{comparison.id}{suffix}.json"
    path.write_text(json.dumps(out, indent=2))
    return out
