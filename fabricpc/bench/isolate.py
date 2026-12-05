"""Run each trial in its own Python process.

A fresh process gets a fresh JAX memory pool, so a trial's peak memory is
its own and not left over from the trial before it. It also means a trial
that crashes hard (out of memory, a segfault in a device driver) cannot
take the other trials down with it.

The child is just the normal command line with ``--trial i --in-process``:
it trains one trial and writes ``trial<i>.json`` like any other run. The
parent only has to start it and read that file back. The child's error
output is always saved next to it as ``trial<i>.stderr.log``. If the child dies
before writing it, the parent writes a failed result with the exit code
and the end of the child's error output, so the run still records what
happened.
"""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Mapping, Optional

from fabricpc.bench.manifest import write_json_atomic
from fabricpc.bench.registry import BenchmarkRow
from fabricpc.bench.runner import TrialResult, seed_for_trial
from fabricpc.bench.settings import setting_value

_STDERR_KEPT = 4000  # characters from the end of a dead child's stderr


def child_command(
    row_id: str,
    trial: int,
    out_dir,
    *,
    num_epochs: Optional[float] = None,
    warmup_steps: int = 5,
    timed_steps: int = 30,
    zoo_dir=None,
    curve_batches: Optional[int] = None,
    diagnostics: bool = True,
    max_eval_batches: Optional[int] = None,
    max_train_steps: Optional[int] = None,
    settings: Optional[Mapping[str, float]] = None,
) -> List[str]:
    """The command that runs one trial of one row in a new process.

    The child looks the row up by id, so changed ``settings`` (see
    ``fabricpc.bench.settings``) go along as ``--set name=value``.
    """
    cmd = [sys.executable, "-m", "fabricpc.bench", row_id]
    cmd += ["--trial", str(trial), "--in-process", "--out", str(out_dir)]
    cmd += ["--warmup", str(warmup_steps), "--timed", str(timed_steps)]
    if num_epochs is not None:
        cmd += ["--epochs", str(float(num_epochs))]
    if zoo_dir is not None:
        cmd += ["--zoo", str(zoo_dir)]
    if curve_batches is not None:
        cmd += ["--curve-batches", str(curve_batches)]
    if not diagnostics:
        cmd += ["--no-diagnostics"]
    if max_eval_batches is not None:
        cmd += ["--max-eval-batches", str(max_eval_batches)]
    if max_train_steps is not None:
        cmd += ["--max-train-steps", str(max_train_steps)]
    for name, value in (settings or {}).items():
        cmd += ["--set", f"{name}={setting_value(name, value)!r}"]
    return cmd


# Seconds one trial's process may run before it is stopped and recorded as
# failed. Unset means no limit. Set it well above the longest trial you
# expect: it exists so a hung GPU cannot hold a whole queue forever.
TIMEOUT_ENV = "FABRICPC_BENCH_TRIAL_TIMEOUT_S"


def trial_timeout_s() -> Optional[float]:
    """The time limit from ``TIMEOUT_ENV``, or None when it is not set."""
    text = os.environ.get(TIMEOUT_ENV, "").strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        seconds = float("nan")
    if not seconds > 0 or seconds == float("inf"):
        raise ValueError(
            f"{TIMEOUT_ENV} must be a number of seconds above 0, got {text!r}"
        )
    return seconds


def run_trial_in_child(
    row: BenchmarkRow,
    trial: int,
    out_dir,
    *,
    num_epochs: Optional[float] = None,
    warmup_steps: int = 5,
    timed_steps: int = 30,
    zoo_dir=None,
    curve_batches: Optional[int] = None,
    diagnostics: bool = True,
    max_eval_batches: Optional[int] = None,
    max_train_steps: Optional[int] = None,
) -> TrialResult:
    """Run one trial in a new process and return what it wrote."""
    path = Path(out_dir) / row.id / f"trial{trial}.json"
    # A file left from an earlier run must not pass for this one's result.
    path.unlink(missing_ok=True)

    cmd = child_command(
        row.id,
        trial,
        out_dir,
        num_epochs=num_epochs,
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        zoo_dir=zoo_dir,
        curve_batches=curve_batches,
        diagnostics=diagnostics,
        max_eval_batches=max_eval_batches,
        max_train_steps=max_train_steps,
        settings=row.settings,
    )
    limit = trial_timeout_s()
    # stdout passes straight through so training progress still shows.
    try:
        proc = subprocess.run(cmd, stderr=subprocess.PIPE, text=True, timeout=limit)
        stderr, ended = proc.stderr or "", f"ended with exit code {proc.returncode}"
    except subprocess.TimeoutExpired as e:  # run() has already stopped the child
        stderr = e.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        ended = f"was stopped at the time limit of {limit:g} s ({TIMEOUT_ENV})"
    # Keep stderr even when the trial worked: JAX's "falling back to CPU"
    # warning and NaN warnings only ever show up there.
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / f"trial{trial}.stderr.log").write_text(stderr)

    why = "before writing a result"
    if path.exists():
        try:
            return TrialResult(**json.loads(path.read_text()))
        except (ValueError, TypeError):
            # Trial files are written whole (write_json_atomic), so this is a
            # file from something else; do not let it take the queue down.
            why = "and its result file could not be read"

    epochs = num_epochs if num_epochs is not None else row.train_config["num_epochs"]
    result = TrialResult(
        row_id=row.id,
        trial=trial,
        seed=seed_for_trial(trial),
        algorithm=row.algorithm,
        n_params=0,
        num_epochs=float(epochs),
        status="failed",
        error=(
            f"the trial's process {ended} {why}. End of its error output:\n"
            f"{stderr[-_STDERR_KEPT:]}"
        ),
    )
    write_json_atomic(path, dataclasses.asdict(result))
    return result
