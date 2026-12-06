"""A run that is cut off, restarted or goes wrong must stay honest.

Each trial says which code and device made it; a resume refuses to mix two
of either; a trial whose numbers blew up says so; a trial whose saved weights
are gone is trained again; and a trial file is never left half written.
"""

import dataclasses
import json
import sys

import jax.numpy as jnp
import pytest

from fabricpc.bench import isolate, registry, runner
from fabricpc.bench.__main__ import main as cli_main
from fabricpc.bench.band import check_band
from fabricpc.bench.registry import COMPARISONS, ROWS
from fabricpc.bench.runner import finished_trial, run_trial
from fabricpc.bench.summary import summarize_row
from fabricpc.bench.trend import lower_is_better
from fabricpc.bench.writer import validate
from tests.test_bench_runner import fake_mnist_loaders

SHA_A = "a" * 40
SHA_B = "b" * 40


def main(argv):
    return cli_main([*argv, "--in-process"])


def tiny_row(monkeypatch, rng_key):
    base = registry.ROWS["mnist-mlp-spc"]
    loaders = fake_mnist_loaders(rng_key)
    tiny = dataclasses.replace(
        base, id="tiny-mlp-spc", dataset="tiny", loader_factory=lambda seed: loaders
    )
    monkeypatch.setitem(registry.ROWS, "tiny-mlp-spc", tiny)
    return tiny


def tiny_args(tmp_path, *extra):
    quick = ["--trials", "2", "--epochs", "1", "--warmup", "1", "--timed", "2"]
    return ["tiny-mlp-spc", "--out", str(tmp_path), *quick, "--fast", *extra]


def quick_trial(row, tmp_path, rng_key, trial=0, **kw):
    return run_trial(
        row,
        trial=trial,
        out_dir=tmp_path,
        loaders=fake_mnist_loaders(rng_key),
        num_epochs=1,
        warmup_steps=1,
        timed_steps=2,
        curve_batches=0,
        diagnostics=False,
        **kw,
    )


def read_trial(tmp_path, trial=0, row_id="tiny-mlp-spc"):
    return json.loads((tmp_path / row_id / f"trial{trial}.json").read_text())


def edit_trial(tmp_path, trial, **changes):
    path = tmp_path / "tiny-mlp-spc" / f"trial{trial}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


# --- which code and device made a trial ---------------------------------------


def test_a_trial_records_the_commit_and_the_device(tmp_path, rng_key, monkeypatch):
    monkeypatch.setattr(runner, "_git_sha", lambda: SHA_A)

    result = quick_trial(ROWS["mnist-mlp-backprop"], tmp_path, rng_key)

    assert result.git_sha == SHA_A
    assert result.device == runner.device_label()
    assert ":" in result.device  # backend:kind, e.g. "gpu:Tesla T4"
    on_disk = read_trial(tmp_path, row_id="mnist-mlp-backprop")
    assert on_disk["git_sha"] == SHA_A and on_disk["device"] == result.device


@pytest.mark.parametrize(
    "field, old", [("git_sha", SHA_B), ("device", "gpu:Some Other Card")]
)
def test_resume_refuses_trials_from_other_code_or_another_device(
    tmp_path, monkeypatch, rng_key, capsys, field, old
):
    tiny_row(monkeypatch, rng_key)
    monkeypatch.setattr(runner, "_git_sha", lambda: SHA_A)
    assert main(tiny_args(tmp_path)) == 0
    edit_trial(tmp_path, 0, **{field: old})
    capsys.readouterr()

    code = main(tiny_args(tmp_path, "--resume"))

    assert code == 2
    err = capsys.readouterr().err
    assert "trial 0" in err and old in err
    assert read_trial(tmp_path, 0)[field] == old  # nothing was redone or deleted


def test_resume_accepts_old_trials_that_recorded_neither(
    tmp_path, monkeypatch, rng_key
):
    tiny_row(monkeypatch, rng_key)
    assert main(tiny_args(tmp_path)) == 0
    edit_trial(tmp_path, 0, git_sha=None, device=None)

    assert main(tiny_args(tmp_path, "--resume")) == 0


def test_resume_keeps_the_first_manifest_and_notes_the_restart(
    tmp_path, monkeypatch, rng_key
):
    tiny_row(monkeypatch, rng_key)
    assert main(tiny_args(tmp_path)) == 0
    path = tmp_path / "tiny-mlp-spc" / "manifest.json"
    first = json.loads(path.read_text())

    assert main(tiny_args(tmp_path, "--resume")) == 0

    after = json.loads(path.read_text())
    assert after["created_utc"] == first["created_utc"]
    assert after["command"] == first["command"]
    assert len(after["resumes"]) == 1
    assert {"resumed_utc", "git_sha", "devices", "command"} <= set(after["resumes"][0])
    assert "--resume" in after["resumes"][0]["command"]


# --- a trial that blew up ------------------------------------------------------


def test_a_healthy_trial_is_not_marked_diverged(tmp_path, rng_key):
    result = quick_trial(ROWS["mnist-mlp-backprop"], tmp_path, rng_key)

    assert result.status == "ok"
    assert result.diverged is False and result.diverged_reason is None


def test_a_trial_with_non_finite_weights_is_marked_diverged(
    tmp_path, rng_key, monkeypatch
):
    import jax

    real_train = runner.train

    def nan_like(x):
        floating = jnp.issubdtype(x.dtype, jnp.floating)
        return jnp.full_like(x, jnp.nan) if floating else x

    def train_then_break(params, *args, **kwargs):
        trained = real_train(params, *args, **kwargs)
        return trained._replace(params=jax.tree_util.tree_map(nan_like, trained.params))

    monkeypatch.setattr(runner, "train", train_then_break)

    result = quick_trial(ROWS["mnist-mlp-backprop"], tmp_path, rng_key)

    # Accuracy stays a normal-looking number (argmax of NaN picks class 0),
    # which is exactly why the trial has to say it diverged.
    assert result.status == "ok"
    assert result.diverged is True
    assert "weights" in result.diverged_reason


def test_the_summary_counts_diverged_seeds_and_the_band_refuses_them(
    tmp_path, monkeypatch, rng_key, capsys
):
    row = tiny_row(monkeypatch, rng_key)
    assert main(tiny_args(tmp_path, "--trials", "3")) == 0
    edit_trial(tmp_path, 1, diverged=True, diverged_reason="weights are not finite")

    summary = summarize_row(tmp_path, row.id)

    assert summary.n_diverged == 1
    assert summary.diverged_seeds == [1000]
    full = dataclasses.replace(
        summary, num_epochs=float(row.train_config["num_epochs"])
    )
    verdict = check_band(row, full)
    assert verdict.status == "fail"
    assert "diverged" in verdict.reason


def test_the_cli_says_when_a_seed_diverged(tmp_path, monkeypatch, rng_key, capsys):
    tiny_row(monkeypatch, rng_key)
    real = runner.run_trial

    def diverging(row, trial, *a, **k):
        result = real(row, trial, *a, **k)
        if trial == 1:
            edit_trial(
                tmp_path, 1, diverged=True, diverged_reason="weights are not finite"
            )
            result = dataclasses.replace(
                result, diverged=True, diverged_reason="weights are not finite"
            )
        return result

    from fabricpc.bench import __main__ as cli

    monkeypatch.setattr(cli, "run_trial", diverging)

    main(tiny_args(tmp_path))

    out = capsys.readouterr()
    assert "DIVERGED" in out.out + out.err
    assert "1 of 2 seeds diverged" in out.out + out.err


# --- saved weights on resume ----------------------------------------------------


def test_a_trial_whose_saved_weights_are_gone_is_not_finished(tmp_path, rng_key):
    import shutil

    row = ROWS["mnist-mlp-backprop"]
    zoo = tmp_path / "zoo"
    result = quick_trial(row, tmp_path, rng_key, zoo_dir=zoo)
    asked = dict(out_dir=tmp_path, row_id=row.id, trial=0, num_epochs=1)
    assert finished_trial(**asked, zoo_dir=zoo) is True

    shutil.rmtree(tmp_path / result.checkpoint)

    assert finished_trial(**asked, zoo_dir=zoo) is False
    assert finished_trial(**asked) is True  # no zoo asked for: nothing to miss


def test_a_trial_saved_without_weights_is_not_finished_when_a_zoo_is_asked_for(
    tmp_path, rng_key
):
    row = ROWS["mnist-mlp-backprop"]
    quick_trial(row, tmp_path, rng_key)

    assert finished_trial(tmp_path, row.id, 0, 1, zoo_dir=tmp_path / "zoo") is False


def test_validate_reports_a_recorded_checkpoint_that_is_missing(
    tmp_path, monkeypatch, rng_key
):
    import shutil

    tiny_row(monkeypatch, rng_key)
    zoo = tmp_path / "zoo"
    assert main(tiny_args(tmp_path, "--zoo", str(zoo))) == 0
    assert validate(tmp_path) == []

    shutil.rmtree(tmp_path / read_trial(tmp_path, 0)["checkpoint"])

    problems = validate(tmp_path)
    assert len(problems) == 1
    assert "trial0.json" in problems[0] and "saved weights" in problems[0]


# --- trial files are whole or absent --------------------------------------------


def test_a_trial_file_is_written_whole_or_not_at_all(tmp_path, rng_key, monkeypatch):
    row = ROWS["mnist-mlp-backprop"]
    seen = {}
    real_replace = runner.os.replace

    def spy(src, dst):
        # At the moment the file gets its real name it is already complete.
        seen["complete"] = json.loads(open(src).read())["status"]
        seen["final_existed"] = (tmp_path / row.id / "trial0.json").exists()
        return real_replace(src, dst)

    monkeypatch.setattr(runner.os, "replace", spy)

    quick_trial(row, tmp_path, rng_key)

    assert seen == {"complete": "ok", "final_existed": False}
    assert [p.name for p in (tmp_path / row.id).glob("trial0*")] == ["trial0.json"]


def test_a_half_written_trial_file_is_a_failed_trial_not_a_crash(tmp_path, monkeypatch):
    row = ROWS["mnist-mlp-spc"]
    path = tmp_path / row.id / "trial0.json"
    monkeypatch.setattr(
        isolate,
        "child_command",
        lambda *a, **k: [
            sys.executable,
            "-c",
            "import os, pathlib; p = pathlib.Path(%r); "
            "p.parent.mkdir(parents=True, exist_ok=True); "
            'p.write_text(\'{"row_id": "mnist\'); os._exit(9)' % str(path),
        ],
    )

    result = isolate.run_trial_in_child(row, 0, tmp_path)

    assert result.status == "failed"
    assert "could not be read" in result.error
    assert json.loads(path.read_text())["status"] == "failed"


def test_a_trial_that_runs_past_the_time_limit_is_a_failed_trial(tmp_path, monkeypatch):
    row = ROWS["mnist-mlp-spc"]
    monkeypatch.setattr(
        isolate,
        "child_command",
        lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(60)"],
    )
    monkeypatch.setenv(isolate.TIMEOUT_ENV, "1")

    result = isolate.run_trial_in_child(row, 0, tmp_path)

    assert result.status == "failed"
    assert "time limit" in result.error and "1" in result.error
    assert json.loads((tmp_path / row.id / "trial0.json").read_text())["status"] == (
        "failed"
    )


@pytest.mark.parametrize("value", ["0", "-5", "soon"])
def test_a_bad_time_limit_is_refused_by_name(tmp_path, monkeypatch, value):
    monkeypatch.setenv(isolate.TIMEOUT_ENV, value)

    with pytest.raises(ValueError, match=isolate.TIMEOUT_ENV):
        isolate.trial_timeout_s()


def test_no_time_limit_unless_one_is_set(monkeypatch):
    monkeypatch.delenv(isolate.TIMEOUT_ENV, raising=False)

    assert isolate.trial_timeout_s() is None


# --- the continual family is judged on what it is for ---------------------------


def test_the_continual_family_is_compared_on_mean_accuracy():
    assert COMPARISONS["fashionmnist-continual"].metric == "mean_accuracy"
    for algo in ("spc", "epc", "backprop"):
        assert ROWS[f"fashionmnist-continual-{algo}"].metric == "mean_accuracy"


def test_forgetting_per_gain_is_lower_is_better():
    assert lower_is_better("forgetting_per_gain")
    assert lower_is_better("forgetting")
    assert not lower_is_better("mean_accuracy")


def test_a_row_scored_from_its_curve_keeps_the_curve_under_fast(tmp_path, rng_key):
    """--fast turns the curve off; a row whose scores are read from the
    curve (the continual rows) would then lose every one of them."""
    base = ROWS["mnist-mlp-backprop"]
    row = dataclasses.replace(
        base,
        id="curve-scored",
        curve_summary=lambda points: {"n_points": float(len(points))},
    )

    result = quick_trial(row, tmp_path, rng_key)  # quick_trial asks for curve 0

    assert result.metrics["n_points"] == 1.0
    assert result.curve is not None


# --- diverged means the weights or the headline score, not any side score ---


def test_an_overflowing_side_score_does_not_mark_a_healthy_trial_diverged():
    # A text row's settled perplexity is exp(loss) and can overflow to inf
    # while the weights and the headline forward_perplexity are fine.
    params = {"w": jnp.ones((2, 2))}
    scores = {"forward_perplexity": 5.2, "perplexity": float("inf")}
    assert runner._why_diverged(params, scores, "forward_perplexity") is None


def test_a_headline_score_that_is_not_a_number_marks_the_trial_diverged():
    params = {"w": jnp.ones((2, 2))}
    why = runner._why_diverged(params, {"accuracy": float("nan")}, "accuracy")
    assert "accuracy" in why


def test_non_finite_weights_mark_the_trial_diverged_whatever_the_scores():
    params = {"w": jnp.array([1.0, jnp.nan])}
    assert "weights" in runner._why_diverged(params, {"accuracy": 0.1}, "accuracy")
