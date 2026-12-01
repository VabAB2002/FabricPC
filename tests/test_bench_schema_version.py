"""Tests that the result files of every kind carry a schema version (SFR-064).

The trial, summary and manifest files are tested in addition the code that writes
them, and trials.csv in the results tests; this file covers the remaining items:
comparison files, regress.json, probe report and model zoo's metadata.
"""

import dataclasses
import json

import jax.numpy as jnp

from fabricpc.bench.definitions.registry import COMPARISONS, ROWS
from fabricpc.bench.run.manifest import SCHEMA_VERSION
from fabricpc.bench.run.runner import TrialResult


def _trial_files(out, row_id, scores, algorithm):
    """Trial files for one row."""
    for i, score in enumerate(scores):
        r = TrialResult(
            row_id=row_id,
            trial=i,
            seed=i * 1000,
            algorithm=algorithm,
            n_params=10,
            metrics={"accuracy": score},
            step_time_ms=10.0,
            num_epochs=1.0,
            status="ok",
        )
        path = out / row_id / f"trial{i}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(r)))


# TC-U06-1: every result file carries the schema version (SFR-064)
def test_compare_files_carry_the_schema_version(tmp_path):
    from fabricpc.bench.stats.compare import compare_family
    from fabricpc.bench.stats.summary import compare_rows

    _trial_files(tmp_path, "mnist-mlp-spc", [0.90, 0.92, 0.94], "spc")
    _trial_files(tmp_path, "mnist-mlp-epc", [0.92, 0.93, 0.94], "epc")
    _trial_files(tmp_path, "mnist-mlp-backprop", [0.91, 0.91, 0.91], "backprop")

    out = compare_family(tmp_path, COMPARISONS["mnist-mlp"], metric="accuracy")
    family = json.loads((tmp_path / "compare-mnist-mlp.json").read_text())
    assert family["schema_version"] == SCHEMA_VERSION
    assert family == out  # the file and the returned value agree

    compare_rows(tmp_path, "mnist-mlp-spc", "mnist-mlp-backprop", metric="accuracy")
    pair = tmp_path / "compare-mnist-mlp-spc-vs-mnist-mlp-backprop.json"
    assert json.loads(pair.read_text())["schema_version"] == SCHEMA_VERSION


def test_regress_json_carries_the_schema_version(tmp_path, monkeypatch):
    from fabricpc.bench.cli import regress

    monkeypatch.setattr(regress, "validate", lambda out: [])
    monkeypatch.setattr(regress, "run_report", lambda *a, **k: "")

    regress.run_regress(tmp_path, lambda check: (0, None), ())

    saved = json.loads((tmp_path / "regress.json").read_text())
    assert saved["schema_version"] == SCHEMA_VERSION


def test_probe_file_carries_the_schema_version(tmp_path):
    from fabricpc.bench.run import probe

    path = probe.write_probe(tmp_path, {"target": "mnist-mlp", "rows": []})

    assert json.loads(path.read_text())["schema_version"] == SCHEMA_VERSION


def test_zoo_metadata_file_carries_the_schema_version(tmp_path):
    from fabricpc.bench.run.zoo import save_params

    row = ROWS["mnist-mlp-spc"]
    path = save_params(tmp_path / "zoo", row, 0, {"w": jnp.ones(3)}, meta={"seed": 0})

    sidecar = json.loads(path.with_suffix(".json").read_text())
    assert sidecar["schema_version"] == SCHEMA_VERSION
    assert sidecar["row_id"] == row.id