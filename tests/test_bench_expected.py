"""Expected scores for the small families, set from their first full runs."""

import pytest

from fabricpc.bench.band import check_band
from fabricpc.bench.expected import EXPECTED, SOURCE, SOURCES, source_for
from fabricpc.bench.registry import COMPARISONS, ROWS
from fabricpc.bench.summary import RowSummary

FAMILIES = [
    "mnist-mlp",
    "fashionmnist-mlp",
    "mnist-autoencoder",
    "patterns64-hopfield",
    "fashionmnist-continual",
    "mnist-fcresnet8",
    "mnist-fcresnet16",
    "mnist-fcresnet32",
    "mnist-fcresnet64",
    "mnist-fcresnet128",
]


@pytest.mark.parametrize("family", FAMILIES)
def test_every_row_of_a_finished_family_has_an_expected_score(family):
    for row_id in COMPARISONS[family].rows:
        ref = ROWS[row_id].reference
        assert ref is not None, row_id
        assert ref.metric == ROWS[row_id].metric
        assert ref.source == source_for(row_id)


def test_expected_scores_are_only_for_rows_that_exist():
    assert set(EXPECTED) <= set(ROWS)
    assert len(EXPECTED) == 3 * len(FAMILIES)


def test_a_family_that_has_not_had_a_full_run_has_no_expected_score():
    assert ROWS["cifar10-vgg5-spc"].reference is None
    assert ROWS["cifar10-resnet18-spc"].reference is None


def test_each_expected_score_names_the_run_it_came_from():
    # The 128-layer family ran a day later on a newer commit than the rest.
    assert source_for("mnist-mlp-spc") == SOURCE
    assert "4a3ba05" in source_for("mnist-fcresnet64-epc")
    for algo in ("spc", "epc", "backprop"):
        late = source_for(f"mnist-fcresnet128-{algo}")
        assert "b9ec989" in late and "2026-12-07" in late
    assert set(SOURCES) <= set(EXPECTED)


@pytest.mark.parametrize("row_id", sorted(EXPECTED))
def test_the_allowed_miss_covers_the_noise_of_the_run_that_set_it(row_id):
    # The expected score is itself a mean of 10 seeds. A band tighter than
    # two of its standard errors would fail honest reruns by chance.
    _, value, se = EXPECTED[row_id]
    ref = ROWS[row_id].reference
    assert ref.value == value
    assert ref.floor >= 2 * se
    assert ref.floor <= max(0.005, 0.25 * abs(value))  # and not so wide it is empty


@pytest.mark.parametrize("row_id", sorted(EXPECTED))
def test_a_run_that_lands_on_the_expected_score_passes(row_id):
    row = ROWS[row_id]
    metric, value, se = EXPECTED[row_id]
    summary = RowSummary(
        row_id=row_id,
        algorithm=row.algorithm,
        n_ok=10,
        n_failed=0,
        seeds=[i * 1000 for i in range(10)],
        metrics={metric: {"mean": value, "std": se * 10**0.5, "se": se, "n": 10}},
        num_epochs=float(row.train_config["num_epochs"]),
    )
    assert check_band(row, summary).status == "pass"


def test_a_small_error_score_has_a_band_in_its_own_units():
    ref = ROWS["mnist-autoencoder-backprop"].reference
    assert ref.metric == "reconstruction_mse"
    assert ref.floor < 0.002  # not accuracy's 0.005, which is half its value
