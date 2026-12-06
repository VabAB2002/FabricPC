"""The report, the band and validate must not hide or blur what a run did.

Found in the review before the first GPU runs: small numbers printed as
0.0000, a tuned run judged against the untuned expected score, a wrong
"short run" label, dropped seeds not named, the same comparison shown twice
from two files, and a validate that only counted files.
"""

import dataclasses
import json

from fabricpc.bench import report
from fabricpc.bench.band import check_band
from fabricpc.bench.report import build_report, render
from fabricpc.bench.settings import apply_settings
from fabricpc.bench.writer import validate
from tests.test_bench_band import _row, _summary
from tests.test_bench_report import _family_compare, _write_row
from tests.test_bench_writer import _edit, _write_run

# --- small numbers keep their digits ---------------------------------------


def test_small_numbers_keep_three_digits_that_mean_something():
    assert report._fmt(0.9812) == "0.9812"
    assert report._fmt(0.0123) == "0.0123"
    assert report._fmt(0.008941) == "0.00894"
    assert report._fmt(0.00012345) == "0.000123"
    assert report._fmt(0.0) == "0.0000"
    assert report._fmt(None) == "-"
    assert "e" in report._fmt(1.23e-9)


def test_a_metric_cell_shows_the_spread_of_a_small_score():
    cell = report._metric_cell({"mean": 0.0089, "se": 0.00012, "n": 10, "std": 0.0004})
    assert "± 0.00012" in cell
    assert cell.startswith("0.00890 ")
    assert "0.0000" not in cell


def test_a_metric_cell_for_accuracy_looks_as_before():
    cell = report._metric_cell({"mean": 0.9812, "se": 0.0011, "n": 10, "std": 0.003})
    assert cell.startswith("0.9812 ± 0.0011")


def test_a_small_difference_keeps_its_sign_and_digits():
    assert report._sign(0.00017) == "+0.000170"
    assert report._sign(-0.0045) == "-0.00450"
    assert report._sign(-0.0229) == "-0.0229"
    assert report._sign(0.0) == "+0.0000"


def test_the_curve_cell_shows_where_a_small_score_went():
    trials = [
        {"curve": [{"epoch": 1, "mse": 0.0312}, {"epoch": 2, "mse": 0.0089}]},
    ]
    cell = report._curve_cell(trials, "mse")
    assert "0.031 → 0.0089" in cell


def test_the_band_reason_keeps_the_digits_of_a_small_score():
    row = _row(value=0.0089, floor=0.0005, metric="reconstruction_mse")
    verdict = check_band(row, _summary(0.00894, 0.00012, metric="reconstruction_mse"))
    assert "0.00894" in verdict.reason and "0.00890" in verdict.reason


# --- the band -----------------------------------------------------------------


def test_a_tuned_run_is_not_judged_against_the_untuned_expected_score():
    row = apply_settings(_row(), {"lr_scale": 2.0})
    verdict = check_band(row, _summary(0.98, 0.001))
    assert verdict.status == "not_comparable"
    assert "tuned" in verdict.reason


def test_the_report_says_why_a_row_was_not_comparable(tmp_path):
    fam = tmp_path / "cifar10-vgg5"
    row_dir = _write_row(
        fam, "cifar10-vgg5-spc", "spc", acc=0.6, se=0.01, band="not_comparable"
    )
    _edit(
        row_dir / "summary.json",
        band={"status": "not_comparable", "reason": "1 seeds failed; only a run"},
    )
    page = render(build_report(tmp_path))
    assert "short run" not in page
    assert "not comparable: 1 seeds failed" in page


# --- seeds that dropped out -----------------------------------------------


def _trial(row_dir, i, seed, status="ok", **extra):
    data = {
        "row_id": row_dir.name,
        "trial": i,
        "seed": seed,
        "status": status,
        "metrics": {"accuracy": 0.6} if status == "ok" else {},
        **extra,
    }
    (row_dir / f"trial{i}.json").write_text(json.dumps(data))


def test_the_report_names_the_seeds_that_failed_or_diverged(tmp_path):
    fam = tmp_path / "cifar10-vgg5"
    row_dir = _write_row(fam, "cifar10-vgg5-spc", "spc", acc=0.6, se=0.01, n=2)
    _edit(row_dir / "summary.json", n_failed=1, n_diverged=1, diverged_seeds=[0])
    _trial(row_dir, 0, 0, diverged=True)
    _trial(row_dir, 1, 1000)
    _trial(row_dir, 2, 2000, status="failed")
    page = render(build_report(tmp_path))
    assert "seed 2000 failed" in page
    assert "seed 0 diverged" in page


def test_the_report_says_when_a_comparison_left_seeds_out(tmp_path):
    fam = tmp_path / "cifar10-vgg5"
    _write_row(fam, "cifar10-vgg5-spc", "spc", acc=0.6, se=0.01)
    _write_row(fam, "cifar10-vgg5-backprop", "backprop", acc=0.62, se=0.01)
    _family_compare(fam)
    path = fam / "compare-cifar10-vgg5.json"
    data = json.loads(path.read_text())
    data["unpaired_seeds"] = {"cifar10-vgg5-spc": [3000]}
    path.write_text(json.dumps(data))
    page = render(build_report(tmp_path))
    assert "left out" in page and "3000" in page


# --- one comparison, one answer -------------------------------------------


def test_the_same_pair_from_two_files_is_shown_once(tmp_path):
    fam = tmp_path / "cifar10-vgg5"
    _write_row(fam, "cifar10-vgg5-spc", "spc", acc=0.6, se=0.01)
    _write_row(fam, "cifar10-vgg5-backprop", "backprop", acc=0.62, se=0.01)
    _family_compare(fam)
    old_pair = {
        "row_a": "cifar10-vgg5-spc",
        "row_b": "cifar10-vgg5-backprop",
        "metric": "accuracy",
        "mean_diff": -0.5555,
        "se_diff": 0.001,
        "p_value": 0.5,
        "n": 2,
    }
    (fam / "compare-cifar10-vgg5-spc-vs-cifar10-vgg5-backprop.json").write_text(
        json.dumps(old_pair)
    )
    page = render(build_report(tmp_path))
    assert "-0.5555" not in page
    assert "-0.0229" in page
    assert "compare-cifar10-vgg5-spc-vs-cifar10-vgg5-backprop.json" in page


# --- validate reads the numbers -------------------------------------------


def test_validate_reports_a_summary_whose_mean_is_not_the_trials_mean(tmp_path):
    row_dir = _write_run(tmp_path)
    summary = json.loads((row_dir / "summary.json").read_text())
    summary["metrics"]["accuracy"]["mean"] = 0.5
    (row_dir / "summary.json").write_text(json.dumps(summary))
    assert any("accuracy" in p and "does not match" in p for p in validate(tmp_path))


def test_validate_reports_a_compare_file_older_than_the_trials(tmp_path):
    from fabricpc.bench.manifest import SCHEMA_VERSION

    row_dir = _write_run(tmp_path)
    stale = {
        "schema_version": SCHEMA_VERSION,
        "metric": "accuracy",
        "seeds": [0, 1000, 2000],
        "contrasts": [{"arm_a": row_dir.name, "arm_b": row_dir.name}],
    }
    (tmp_path / "compare-x.json").write_text(json.dumps(stale))
    problems = validate(tmp_path)
    assert any("compare-x.json" in p and "out of date" in p for p in problems)


def test_validate_accepts_a_compare_file_that_matches_the_trials(tmp_path):
    from fabricpc.bench.manifest import SCHEMA_VERSION

    row_dir = _write_run(tmp_path)
    good = {
        "schema_version": SCHEMA_VERSION,
        "metric": "accuracy",
        "seeds": [0, 1000],
        "contrasts": [{"arm_a": row_dir.name, "arm_b": row_dir.name}],
    }
    (tmp_path / "compare-x.json").write_text(json.dumps(good))
    assert validate(tmp_path) == []


def test_the_summary_dataclass_still_round_trips():
    s = _summary(0.98, 0.001)
    assert dataclasses.asdict(s)["n_ok"] == 5


def test_the_depth_table_keeps_two_runs_of_one_row_apart(tmp_path):
    # Two folders side by side that both hold mnist-fcresnet8-spc: neither
    # may silently replace the other in the depth table.
    for name, acc in (("first", 0.9234), ("second", 0.5011)):
        _write_row(tmp_path / name, "mnist-fcresnet8-spc", "spc", acc=acc, se=0.01)
    page = render(build_report(tmp_path))
    depth = page[page.index("against depth") :]
    assert "0.9234" in depth and "0.5011" in depth
