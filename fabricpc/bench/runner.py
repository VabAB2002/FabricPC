"""Run one trial of one benchmark row and save the result as JSON."""

import itertools
import json
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import jax

from fabricpc.bench.compute import count_compute
from fabricpc.bench.manifest import SCHEMA_VERSION, _git_sha, write_json_atomic
from fabricpc.bench.diagnostics import diagnose
from fabricpc.bench.methods import METHODS
from fabricpc.bench.measure import (
    TIMING_VERSION,
    epc_regime,
    memory_snapshot,
    time_steps,
)
from fabricpc.bench.registry import BenchmarkRow
from fabricpc.bench.xla_flops import xla_compute
from fabricpc.bench.zoo import save_params
from fabricpc.core.inference import InferenceBase
from fabricpc.training import InferenceRateController, evaluate, train
from fabricpc.training.trainer import build_clamps, convert_batch

# The trainer knows two algorithms. Both PC solvers use "pc"; the solver
# itself lives inside the graph the row's model factory built.
_TRAINER_ALGORITHM = {name: m.trainer for name, m in METHODS.items()}

# Any fixed number works; it just keeps the timing key apart from the three
# keys the experiment framework uses.
_TIMING_STREAM = 7


def _plain_setting(value):
    """A solver setting as JSON: numbers stay numbers, solvers nest."""
    if isinstance(value, InferenceBase):
        return {"class": type(value).__name__, **solver_settings(value)}
    if isinstance(value, (list, tuple)):
        return [_plain_setting(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def solver_settings(inference: InferenceBase) -> Dict[str, object]:
    """A solver's settings (eta_infer, infer_steps, ...) as plain data."""
    return {k: _plain_setting(v) for k, v in inference.config.items()}


def solver_record(structure, algorithm: str) -> Optional[Dict[str, object]]:
    """The settling solver a PC trial trains with: class name and settings.

    None for backprop: its graph carries a solver only so it can be built,
    and it never settles.
    """
    inference = structure.config.get("inference")
    if algorithm == "backprop" or inference is None:
        return None
    return {"class": type(inference).__name__, **solver_settings(inference)}


def total_train_steps(train_loader, num_epochs: float) -> int:
    """Optimizer updates in a run: batches per epoch times epochs, rounded up."""
    return math.ceil(len(train_loader) * float(num_epochs))


DEFAULT_CURVE_BATCHES = 10


class _BatchList:
    """A fixed list of batches that iterates the same way every time."""

    def __init__(self, batches):
        self._batches = list(batches)

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


class _Curve:
    """Scores the model on a small fixed slice of the test set after every
    epoch, so a run that learns and then falls apart shows it as it happens
    (the final score still uses the whole test set)."""

    def __init__(
        self, structure, test_loader, config, key, algorithm, n_batches, metrics=None
    ):
        self.enabled = n_batches > 0
        self.points: List[Dict[str, float]] = []
        self.seconds = 0.0
        self._metrics = metrics
        if self.enabled:
            self._args = (structure, config, key, algorithm)
            self._batches = _BatchList(itertools.islice(test_loader, n_batches))

    def on_epoch(self, ctx):
        t0 = time.perf_counter()
        _, config, key, algorithm = self._args
        # ctx.structure, not the one training started with: a followed ePC
        # rate changes the structure during the run.
        raw = evaluate(
            ctx.params,
            ctx.structure,
            self._batches,
            config,
            key,
            algorithm=algorithm,
            metrics=self._metrics,
        )
        point = {"epoch": int(ctx.epoch_idx) + 1}
        point.update({k: float(v) for k, v in raw.items()})
        point["train_energy"] = float(ctx.metrics.get("energy", float("nan")))
        self.points.append(point)
        self.seconds += time.perf_counter() - t0
        return None


FORWARD_PREFIX = "forward_"


def _forward_metrics(
    params, structure, test_loader, config, key, algorithm, metrics, scores=None
):
    """The trained model scored with one plain forward pass, as forward_<name>.

    PC evaluation leaves the output free and lets it keep settling. With a
    cross-entropy output that pushes the outputs to be over-confident, so a
    PC row's loss and perplexity can look worse than the weights really are.
    The forward pass is how the model is used after training, and it scores
    every method the same way. For backprop the normal evaluation already is
    the forward pass, so its numbers are just copied.
    """
    if algorithm == "backprop":
        return {FORWARD_PREFIX + k: v for k, v in metrics.items()}
    raw = evaluate(
        params,
        structure,
        test_loader,
        config,
        key,
        algorithm="backprop",
        metrics=scores,
    )
    return {FORWARD_PREFIX + k: float(v) for k, v in raw.items()}


class _Stopwatch:
    """Adds up the time spent inside the calls it wraps."""

    def __init__(self):
        self.seconds = 0.0

    def wrap(self, fn):
        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - start

        return timed


def probe_batch(loader):
    """The fixed batch the diagnostics, the regime and the safety net read.

    A loader with its own ``probe_batch()`` gives that (the continual rows'
    mixes both tasks); any other gives its first batch.
    """
    own = getattr(loader, "probe_batch", None)
    return own() if callable(own) else next(iter(loader))


def _finite_or_none(value):
    """NaN and infinity as None, so the trial file is strict JSON.

    The safety net logs lambda_min as NaN at every sPC probe (sPC has no
    such number); Python reads NaN back, but jq and JSON.parse do not.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite_or_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(v) for v in value]
    return value


def device_label() -> str:
    """The backend and the card a trial runs on, e.g. ``gpu:Tesla T4``."""
    return f"{jax.default_backend()}:{jax.devices()[0].device_kind}"


def _why_diverged(params, metrics: Dict[str, float], headline: str) -> Optional[str]:
    """Why a trained model counts as blown up, or None when it is healthy.

    A model whose weights went NaN still gets a normal-looking accuracy
    (argmax of NaN picks class 0, so it scores like guessing), which is why
    the weights themselves are checked and not only the scores.

    Of the scores only ``headline`` (the row's metric) counts. A side score
    can be not finite on a healthy model: a text row's settled perplexity
    is exp(loss) and overflows long before the forward one is in trouble.
    """
    leaves = jax.tree_util.tree_leaves(params)
    bad_weights = any(
        jax.numpy.issubdtype(leaf.dtype, jax.numpy.inexact)
        and not bool(jax.numpy.all(jax.numpy.isfinite(leaf)))
        for leaf in leaves
        if hasattr(leaf, "dtype")
    )
    score = metrics.get(headline)
    reasons = []
    if bad_weights:
        reasons.append("the trained weights are not finite")
    if score is not None and not math.isfinite(score):
        reasons.append(f"{headline} is not a finite number")
    return "; ".join(reasons) or None


def seed_for_trial(trial: int, seed_offset: int = 0) -> int:
    """Same rule as PlannedMultiContrastExperiment, so arms line up."""
    return seed_offset + trial * 1000


@dataclass(frozen=True)
class TrialResult:
    row_id: str
    trial: int
    seed: int
    algorithm: str
    n_params: int
    metrics: Dict[str, float] = field(default_factory=dict)
    compile_time_s: float = 0.0
    step_time_ms: float = 0.0
    train_time_s: float = 0.0
    memory_bytes: Optional[int] = None  # held after warmup
    # Most held by the end of the trial, process-wide. On GPU this includes
    # compile scratch space and can be the same for every algorithm; see
    # step_memory for the compiled training step's own needs.
    peak_memory_bytes: Optional[int] = None
    step_memory: Optional[Dict[str, int]] = None
    # Test metrics and mean training energy after every epoch, on the first
    # ``curve_batches`` test batches (None when turned off).
    curve: Optional[List[Dict[str, float]]] = None
    # Backprop alignment and stiffness at init and after training
    # (fabricpc.bench.diagnostics); None when turned off.
    diagnostics: Optional[Dict[str, Dict[str, object]]] = None
    # ePC rows: EPCInference.regime at init and after training (else None)
    epc_regime: Optional[Dict[str, Dict[str, object]]] = None
    # Rows with rate_control: the controller's summary and every probe
    rate_control: Optional[Dict[str, object]] = None
    # PC rows: the settling solver as built, its class and settings (the
    # safety net's last rate is in rate_control); None for backprop
    solver: Optional[Dict[str, object]] = None
    # Settings changed from the row's own (fabricpc.bench.settings), if any
    settings: Optional[Dict[str, float]] = None
    num_epochs: float = 0.0  # what was trained, after max_train_steps
    # What was asked for, before max_train_steps cut it; --resume matches
    # on this (None in files written before it was recorded).
    requested_epochs: Optional[float] = None
    compute: Dict[str, float] = field(default_factory=dict)
    achieved_tflops: float = 0.0  # flops per update / measured step time
    checkpoint: Optional[str] = None  # zoo path of the trained params
    # Set when the test set was cut to this many batches (a rehearsal run):
    # the scores are then not test-set scores.
    eval_batches_capped: Optional[int] = None
    # Set when training was cut to this many steps (a rehearsal run).
    train_steps_capped: Optional[int] = None
    # How step_time_ms was measured (measure.TIMING_VERSION); None in files
    # written before it was recorded.
    timing_version: Optional[int] = None
    # Seconds of train_time_s spent in the safety net (rows with
    # rate_control only). train_time_s also holds the wait for every batch
    # its callback causes, so compare speed across methods by step_time_ms.
    safety_net_s: Optional[float] = None
    # The commit and the device (device_label) that made this trial; None in
    # files written before they were recorded. --resume refuses to add
    # trials from another commit or card to a folder.
    git_sha: Optional[str] = None
    device: Optional[str] = None
    # True when training blew up: the weights or a score are not finite. The
    # trial stays "ok" (it is what the method did on this seed) but the
    # summary counts it and the band does not pass it.
    diverged: bool = False
    diverged_reason: Optional[str] = None
    status: str = "ok"
    error: Optional[str] = None
    schema_version: int = SCHEMA_VERSION


def run_trial(
    row: BenchmarkRow,
    trial: int,
    out_dir,
    *,
    loaders=None,
    num_epochs: Optional[float] = None,
    warmup_steps: int = 5,
    timed_steps: int = 30,
    seed_offset: int = 0,
    zoo_dir=None,
    curve_batches: int = DEFAULT_CURVE_BATCHES,
    diagnostics: bool = True,
    max_eval_batches: Optional[int] = None,
    max_train_steps: Optional[int] = None,
    measure: bool = True,
    settled: bool = False,
) -> TrialResult:
    """Train the row's model once, measure it, and write ``trial<i>.json``.

    ``loaders`` lets a test pass a small fake dataset. ``num_epochs`` lets a
    caller shorten a run. Both default to what the row says. ``zoo_dir``
    saves the trained params there; None skips saving. ``max_eval_batches``
    scores only that many test batches, for rehearsing a run cheaply; the
    trial records it in ``eval_batches_capped``. ``max_train_steps`` trains
    at most that many steps whatever the dataset's size (the epoch count is
    cut to match), recorded in ``train_steps_capped``.

    ``measure=False`` only trains and scores, for tuning: no step timing,
    FLOP count, memory or regime (``settled`` still reads ePC's regime at
    the end, for its settled fraction).
    """
    seed = seed_for_trial(trial, seed_offset)
    out_path = Path(out_dir) / row.id / f"trial{trial}.json"
    algorithm = _TRAINER_ALGORITHM[row.algorithm]
    epochs = float(
        num_epochs if num_epochs is not None else row.train_config["num_epochs"]
    )
    requested_epochs = epochs
    made_by = {"git_sha": _git_sha(), "device": device_label()}
    if row.curve_summary is not None and not curve_batches:
        # This row's scores are read from the curve (the continual rows), so
        # turning the curve off (--fast) would drop every one of them.
        curve_batches = DEFAULT_CURVE_BATCHES

    try:
        # Split the seed exactly as PlannedMultiContrastExperiment does, so a
        # trial here trains the same model the experiment framework would.
        # The timing key is drawn off to the side and never touches training.
        master_key = jax.random.PRNGKey(seed)
        graph_key, train_key, eval_key = jax.random.split(master_key, 3)
        timing_key = jax.random.fold_in(master_key, _TIMING_STREAM)

        params, structure = row.model_factory(graph_key)
        solver = solver_record(structure, row.algorithm)
        n_params = int(sum(p.size for p in jax.tree_util.tree_leaves(params)))
        # Timing reads a few batches, so training gets fresh loaders after it
        # (the framework also builds fresh loaders for every arm).
        timing_loader, _ = loaders or row.loader_factory(seed)
        if max_train_steps is not None:
            epochs = min(epochs, max_train_steps / len(timing_loader))
        optimizer = row.optimizer_factory(total_train_steps(timing_loader, epochs))
        timing = memory = regime_at_init = diag_init = None
        if measure:
            timing = time_steps(
                params,
                structure,
                optimizer,
                timing_loader,
                timing_key,
                algorithm=algorithm,
                warmup_steps=warmup_steps,
                timed_steps=timed_steps,
            )
            memory = memory_snapshot().bytes_in_use
        probe = probe_batch(timing_loader)
        if measure:
            regime_at_init = epc_regime(params, structure, probe, timing_key)
            if diagnostics:
                diag_init = diagnose(
                    params, structure, probe, timing_key, row.algorithm
                )
        train_loader, test_loader = loaders or row.loader_factory(seed)
        if max_eval_batches is not None:
            test_loader = _BatchList(itertools.islice(test_loader, max_eval_batches))

        compute, achieved_tflops = {}, 0.0
        if measure:
            # The hand count (sponsor-style, nominal) and XLA's count of what
            # really runs; TFLOP/s uses XLA's when it can be made.
            compute = {
                **asdict(
                    count_compute(
                        params,
                        structure,
                        batch_size=row.batch_size,
                        algorithm=row.algorithm,
                    )
                ),
                **xla_compute(
                    params,
                    structure,
                    optimizer,
                    convert_batch(probe),
                    timing_key,
                    algorithm,
                ),
            }
            flops = compute.get("xla_flops_per_update", compute["flops_per_update"])
            # tflops = flops per update / seconds per update / 1e12
            achieved_tflops = flops / (timing.step_time_ms / 1000.0) / 1e12

        config = {**row.train_config, "num_epochs": epochs}
        t0 = time.perf_counter()
        controller = None
        train_structure = structure
        safety_net = _Stopwatch()
        if row.rate_control is not None:
            # The probe batch is the same fixed batch the regime is read on.
            controller = InferenceRateController(
                structure,
                build_clamps(convert_batch(probe), structure, clamp_target=True),
                target=row.rate_control.target,
                every=row.rate_control.every,
                window=row.rate_control.window,
                key=timing_key,
            )
            train_structure = safety_net.wrap(controller.start)(params)
        curve = _Curve(
            train_structure,
            test_loader,
            config,
            eval_key,
            algorithm,
            curve_batches,
            metrics=row.metrics_for(algorithm),
        )
        trained = train(
            params,
            train_structure,
            train_loader,
            optimizer,
            config,
            train_key,
            algorithm=algorithm,
            verbose=False,
            epoch_callback=curve.on_epoch if curve.enabled else None,
            structure_callback=(
                safety_net.wrap(controller.on_iter) if controller else None
            ),
        )
        # The curve's evaluations are not training time. The safety net's
        # probes are (a followed rate costs them on every run), but only PC
        # rows have one, and its callback makes train() wait for every batch;
        # its own share is kept apart in safety_net_s.
        train_time_s = time.perf_counter() - t0 - curve.seconds
        if controller is not None:
            # Evaluate and read the regime at the rate the run ended on.
            structure = controller.structure

        raw = evaluate(
            trained.params,
            structure,
            test_loader,
            config,
            eval_key,
            algorithm=algorithm,
            metrics=row.metrics_for(algorithm),
        )
        metrics = {k: float(v) for k, v in raw.items()}
        metrics.update(
            _forward_metrics(
                trained.params,
                structure,
                test_loader,
                config,
                eval_key,
                algorithm,
                metrics,
                scores=row.metrics_for("backprop"),
            )
        )
        if row.curve_summary is not None and curve.enabled and curve.points:
            metrics.update(row.curve_summary(curve.points))
        why_diverged = _why_diverged(trained.params, metrics, row.metric)
        peak_memory = memory_snapshot().peak_bytes
        regime = None
        if regime_at_init is not None or (settled and not measure):
            final = epc_regime(trained.params, structure, probe, timing_key)
            if final is not None:
                regime = {"init": regime_at_init, "final": final}

        checkpoint = None
        if zoo_dir is not None:
            path = save_params(
                zoo_dir,
                row,
                trial,
                trained.params,
                meta={"seed": seed, "num_epochs": epochs, "metrics": metrics},
            )
            # Relative to the results folder, so it still points at the
            # weights after the folder is copied somewhere else.
            checkpoint = os.path.relpath(path, out_dir)

        result = TrialResult(
            row_id=row.id,
            trial=trial,
            seed=seed,
            algorithm=row.algorithm,
            n_params=n_params,
            metrics=metrics,
            compile_time_s=timing.compile_time_s if timing else 0.0,
            step_time_ms=timing.step_time_ms if timing else 0.0,
            train_time_s=train_time_s,
            safety_net_s=safety_net.seconds if controller else None,
            memory_bytes=memory,
            peak_memory_bytes=peak_memory,
            step_memory=timing.step_memory if timing else None,
            epc_regime=regime,
            diagnostics=(
                None
                if diag_init is None
                else {
                    "init": diag_init,
                    "final": diagnose(
                        trained.params,
                        structure,
                        probe,
                        timing_key,
                        row.algorithm,
                    ),
                }
            ),
            rate_control=(
                None
                if controller is None
                else _finite_or_none(
                    {"summary": controller.summary(), "history": controller.history}
                )
            ),
            solver=solver,
            curve=curve.points if curve.enabled else None,
            num_epochs=epochs,
            requested_epochs=requested_epochs,
            compute=compute,
            achieved_tflops=achieved_tflops,
            checkpoint=checkpoint,
            eval_batches_capped=max_eval_batches,
            train_steps_capped=max_train_steps,
            timing_version=TIMING_VERSION if timing else None,
            settings=dict(row.settings) or None,
            diverged=why_diverged is not None,
            diverged_reason=why_diverged,
            **made_by,
        )
    except Exception:  # noqa: BLE001 - a failed trial must still be recorded
        result = TrialResult(
            row_id=row.id,
            trial=trial,
            seed=seed,
            algorithm=row.algorithm,
            n_params=0,
            num_epochs=epochs,
            requested_epochs=requested_epochs,
            eval_batches_capped=max_eval_batches,
            train_steps_capped=max_train_steps,
            status="failed",
            error=traceback.format_exc(),
            **made_by,
        )

    write_json_atomic(out_path, asdict(result))
    return result


def finished_trial(
    out_dir,
    row_id: str,
    trial: int,
    num_epochs: float,
    *,
    max_train_steps: Optional[int] = None,
    max_eval_batches: Optional[int] = None,
    settings: Optional[Dict[str, float]] = None,
    zoo_dir=None,
) -> bool:
    """True when ``trial<i>.json`` holds a good result for this run.

    With ``zoo_dir`` (the run saves weights) the trial's saved weights must
    be there too: a result without them is trained again.

    Used by ``--resume``. A failed trial, a missing or broken file, one
    asked for a different number of epochs, or one cut to a different
    number of training steps or test batches, or one trained with other
    ``settings`` (bench.settings; none means the row's own) does not count.
    A shortened trial trains only part of an epoch, so the epochs it was
    asked for are compared, not the epochs it trained.
    """
    path = Path(out_dir) / row_id / f"trial{trial}.json"
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    asked = saved.get("requested_epochs", saved.get("num_epochs"))
    if zoo_dir is not None and not _checkpoint_there(out_dir, saved):
        return False
    return (
        saved.get("status") == "ok"
        and asked == float(num_epochs)
        and saved.get("train_steps_capped") == max_train_steps
        and saved.get("eval_batches_capped") == max_eval_batches
        and (saved.get("settings") or {}) == dict(settings or {})
    )


def _checkpoint_there(out_dir, saved: dict) -> bool:
    """True when the trial's recorded checkpoint folder exists and holds files."""
    rel = saved.get("checkpoint")
    if not rel:
        return False
    path = Path(out_dir) / rel
    return path.is_dir() and any(path.iterdir())


def resume_conflicts(out_dir, row_id: str, n_trials: int) -> List[str]:
    """Why this folder's good trials cannot be added to from here.

    One line per good trial that was made by another commit or on another
    device than this process has. Mixing either in one row makes its mean
    and its step time describe no single piece of code or card. A trial
    that recorded neither (an older file) is accepted.
    """
    now = {"git_sha": _git_sha(), "device": device_label()}
    names = {"git_sha": "commit", "device": "device"}
    problems = []
    for trial in range(n_trials):
        path = Path(out_dir) / row_id / f"trial{trial}.json"
        try:
            saved = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if saved.get("status") != "ok":
            continue  # it will be trained again anyway
        for key, name in names.items():
            was = saved.get(key)
            if was and now[key] and was != now[key]:
                problems.append(
                    f"trial {trial} was made with {name} {was}, this is {now[key]}"
                )
    return problems
