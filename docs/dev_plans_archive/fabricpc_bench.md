# fabricpc.bench: a reproducible benchmark suite and model zoo

Status: implemented. This document describes the code in `fabricpc/bench/` as it stands. It
replaces the v0.2 plan of 2026-09-26, which named functions and files that were later renamed or
never built. Base: FabricPC 0.6.0 (commit 8406e6a). Resolves issue #59. User-facing detail lives
in `docs/user_guides/18_benchmark_suite.md` and `docs/user_guides/19_running_on_a_gpu_server.md`;
this document records what was built, why, and what it changed outside the suite.

## Context

Before this work FabricPC had no reproducible benchmark suite. Its numbers came from demos run once,
with one seed, and nothing checked that "the library still trains a model to the same score after
this change". Issue #59 asks for:

- a suite where every number comes from one command, over several seeds, with a spread, never
  bitwise and never from a single seed;
- the central comparison of state-based PC (sPC, `InferenceSGD`), error-based PC (ePC,
  `EPCInference`) and backprop on one graph, which the unified trainer already makes one flag apart
  (`train(..., algorithm="pc" | "backprop")`);
- the cost of each method (step time, memory, matmuls per update), not only its accuracy;
- a pass/fail band per row, so a setting that runs fast but trains badly fails;
- trained weights (a model zoo) and a results table;
- a test of muPC past 100 layers.

Later issues that the code answers in the same package: #54 (trend tracking for nightly runs),
#64 (graphs with loops: refine with sPC or unroll), #72 (an inference rate that follows the
settle's stiffness), #73 (where the ePC regime bands sit), #74 (`RegimeProbe` under a schedule),
and #53 (a nightly CI job).

The outcome: `python -m fabricpc.bench` with 57 rows in 19 families, one process per trial, JSON
result files with a schema version, paired statistics computed by `fabricpc.experiments`, a band
against expected scores for ten families, CI checks on every push and every night, and tools for
long GPU campaigns (queue, probe, doctor, rehearsal, resume, refresh).

## Design

### Rows, methods and families

A **row** is one dataset, one model and one training method. It is a frozen dataclass,
`BenchmarkRow` in `fabricpc/bench/registry.py`, with an id of the form `<dataset>-<model>-<method>`
(`cifar10-vgg5-spc`). Its main fields:

| Field | Meaning |
|---|---|
| `model_factory` | `(rng_key) -> (params, structure)`; the graph carries its settling solver |
| `loader_factory` | `(seed) -> (train, test)` |
| `optimizer_factory` | `(total_steps) -> optax transform`, so a schedule can see the run length |
| `train_config`, `batch_size` | the trainer's settings |
| `n_trials` | seeds; `DEFAULT_TRIALS = 10`, `--preset fast` is 3 |
| `metric` | the score the row is judged and compared on |
| `reference` | the expected score (`Reference`), or None |
| `rate_control` | the safety net (`RateControl`), PC rows only |
| `eval_metrics`, `curve_summary` | scores for rows that are not classifiers, or that are judged on the learning curve |
| `tune_loader_factory` | train and held-out loaders for `tune`; None means the row cannot be tuned |
| `depth`, `tier`, `settings` | depth for depth sweeps; work order; changes made by `--settings` / `--set` |

The **methods** are listed once, in `fabricpc/bench/methods.py`: `spc` and `epc` (trainer
`"pc"`, they settle) and `backprop`. A **family** is the rows of one dataset and model. Its
`Comparison` (registry) holds the rows and the contrasts: each settling method against backprop,
then the settling methods against each other (sPC vs backprop, ePC vs backprop, ePC vs sPC).
`registry.COMPARISONS` is built from `ROWS`, so a family needs no separate entry. A test checks
that every family trains its rows with one optimizer, so a difference between rows comes from the
learning rule alone (`tests/test_bench_registry.py`).

The 19 families (`python -m fabricpc.bench list`):

| Family | Defined in | Metric | Expected score |
|---|---|---|---|
| `mnist-mlp`, `fashionmnist-mlp` | `registry.py` | `accuracy` | yes |
| `cifar10-vgg5` | `registry.py` | `accuracy` | no |
| `cifar10-resnet18` | `registry.py` | `accuracy` | no |
| `cifar100-vgg5` | `cifar100.py` | `accuracy` | no |
| `tinyimagenet-vgg5` | `tinyimagenet.py` | `accuracy` (also `top5_accuracy`) | no |
| `tinyshakespeare-transformer` | `registry.py` | `forward_perplexity` | no |
| `tinyshakespeare-bpe-transformer` | `bpe.py` | `forward_perplexity` | no |
| `mnist-autoencoder` | `registry.py` | `reconstruction_mse` | yes |
| `patterns64-hopfield` | `rows_hopfield.py` | `bit_accuracy_p20` | yes |
| `cifar10-vgg7`, `cifar10-vgg9`, `cifar10-resnet18lean` | `rows_deep_convnets.py` | `accuracy` | no |
| `mnist-fcresnet8`, `-16`, `-32`, `-64` | `deep.py` | `accuracy` | yes |
| `mnist-fcresnet128` | `deep.py` | `accuracy` | yes |
| `fashionmnist-continual` | `continual.py` | `mean_accuracy` | yes |

Each family has three rows, so there are 57 rows. A family in its own module is added to `ROWS`
with one line in the registry.

New models join through `fabricpc.bench.recipe.pc_family`, which builds one row per method from a
graph builder that takes a settling solver, and `registry.register_family`, which adds them.
`FABRICPC_BENCH_ROWS` (or `--rows-module FILE`) imports a rows file before a command, and child
trial processes inherit it. `examples/bench_add_your_model.py` is a complete example.

### Commands

`python -m fabricpc.bench <target>` (`fabricpc/bench/__main__.py`). The target is a row id, a
family id, or one of these:

| Command | What it does | Code |
|---|---|---|
| `list` | every row and family | `__main__.py` |
| `<row>` / `<family>` | train the row's seeds; a family runs its rows and then compares them | `runner.py`, `isolate.py` |
| `<row> --dry-run` | print the row's settings, train nothing | `__main__.py` |
| `compare <family>` / `compare <row-a> <row-b>` | paired comparison of results on disk | `compare.py`, `summary.py` |
| `validate DIR` | list everything in a results folder that does not add up | `writer.py` |
| `refresh OLD --out NEW` | correct derived numbers in old results without training | `refresh.py` |
| `report DIR` | one Markdown or HTML page for a results folder | `report.py` |
| `smoke` | a short MNIST run with an accuracy floor | `__main__.py` |
| `regress` | tiny fixed-seed runs held to fixed lines | `regress.py` |
| `trend add` / `trend check` | per-row history of runs and a regression check | `trend.py` |
| `probe <row or family>` | time a few steps and estimate a full run's hours and cost | `probe.py` |
| `doctor` | is this machine ready (devices, CUDA plugins, datasets, disk, one step) | `doctor.py` |
| `queue PLAN --out DIR` | work through a plan of jobs, resumable | `queue.py`, `queue_plan.py` |
| `tune <row or family> --budget N` | Optuna search over `lr_scale`, `eta_infer`, `infer_steps` on held-out training data | `tune.py`, `settings.py` |
| `cycles --out DIR` | the loop study of issue #64 | `cycles.py` |

Common flags: `--trials N` (alias `--seeds N`), `--preset fast|standard`, `--epochs E`, `--out`,
`--resume`, `--zoo DIR`, `--metric`, `--margin`, `--settings PATH`, `--set NAME=VALUE`, `--fast`,
`--no-diagnostics`, `--curve-batches`, `--max-train-steps`, `--max-eval-batches`, `--in-process`.
`smoke` and `regress` write to `smoke-results/` and `regress-results/` unless `--out` is given, so a
check never replaces a real run.

### One trial

The parent process starts one child per trial (`isolate.run_trial_in_child`). The child is the
normal command line with `--trial i --in-process`; it calls `runner.run_trial` and writes
`trial<i>.json`. Its error output is saved as `trial<i>.stderr.log`. If the child dies before
writing its file, the parent writes a failed result with the exit code and the end of the error
output.

Inside `run_trial`:

1. Seed: trial `i` uses `seed_for_trial(i) = seed_offset + i * 1000` (`runner.py:231`), the rule
   `PlannedMultiContrastExperiment` uses, so trial `i` of every row in a family sees the same data
   order and initial key.
2. Build the graph and loaders. Count the compute: the nominal hand count
   (`compute.count_compute`) and XLA's own count (`xla_flops.xla_compute`).
3. Time the step `train()` runs (`measure.training_step`, `measure.time_steps`): compile timed on
   its own, then warmup steps (`--warmup`, default 5), then the median of timed steps (`--timed`,
   default 30), each ending in `block_until_ready`. Read `step_memory` from XLA's memory analysis
   of the compiled step.
4. Record diagnostics at init (`diagnostics.diagnose`): per-layer cosine between PC's weight update
   and backprop's on one batch, and the stiffness (λ_max of the error-coordinate Hessian; for sPC
   also η times the settle's own stiffness, `latent_curvature`). ePC rows also record
   `EPCInference.regime`.
5. Train with `train(...)` on fresh loaders for the row's epochs, with the safety net on PC rows,
   and score a fixed slice of the test set after every epoch (the learning curve).
6. Evaluate: the row's metrics, plus the same metrics from one plain forward pass as `forward_*`.
7. Diagnostics and regime again after training; the settled fraction for ePC rows.
8. Check for divergence (`_why_diverged`, `runner.py:204`): weights that are not finite, or a
   headline score that is not finite.
9. With `--zoo`, save the weights (`zoo.save_params`).
10. Write `trial<i>.json` whole or not at all (`manifest.write_json_atomic`, `manifest.py:203`).

`--fast` drops the learning curve and the diagnostics; training and final scores are the same.

### What a run writes

```
<out>/
  <row id>/
    manifest.json          versions, git sha and git_dirty, devices, XLA flags, environment,
                           jax_enable_x64, speed_test_ms, command, row settings, seeds, resumes
    trial<i>.json          one file per seed (status ok or failed, diverged flag)
    trial<i>.stderr.log    the child's error output
    trials.csv             every trial on one line, rebuilt from the JSON files
    summary.json           per metric: mean, std, se, n, ci95_low, ci95_high; band verdict;
                           checkpoints; epc_regime; backprop_alignment; settled_fraction; n_diverged
  compare-<family>.json    the family's paired contrasts
  zoo/<row id>/trial<i>/   Orbax checkpoint of the params (with --zoo)
  zoo/<row id>/trial<i>.json   row id, trial, seed, score
```

The JSON files are the source of truth; `trials.csv` is a view. Every file, compare files
included, carries `schema_version`. A row's summary is only written from two or more good trials.

Each trial records, among others: `metrics` (with the `forward_*` scores), `step_time_ms`,
`compile_time_s`, `train_time_s`, `safety_net_s`, `step_memory`, `peak_memory_bytes`, `compute`
(nominal and XLA counts), `achieved_tflops`, `epc_regime`, `diagnostics`, `solver`, `rate_control`,
`settings`, `curve`, `checkpoint`, `requested_epochs`, `train_steps_capped`,
`eval_batches_capped`, `timing_version`, `git_sha`, `device`, `diverged`, `diverged_reason`. The
benchmark guide gives the meaning of each.

### Schema history

`SCHEMA_VERSION = 12` (`fabricpc/bench/manifest.py:52`). The comment above it is the full history;
in brief:

| Version | Added |
|---|---|
| 1 | first files: trials, summary, manifest |
| 2 | expected score, band verdict, peak memory |
| 3 | summary lists checkpoints and mean peak memory; compare files carry a version |
| 4 | `epc_regime` and `backprop_alignment` in the summary; `eval_batches_capped`; `git_dirty`; Holm p, Hedges' g_z |
| 5 | `speed_test_ms` in the manifest |
| 6 | `holm_family` for two-row compares; `timing_version`, `safety_net_s` |
| 7 | XLA FLOP counts; `achieved_tflops` uses them |
| 8 | `requested_epochs` |
| 9 | `solver`; `settled_fraction` |
| 10 | `settings` (tuned changes) |
| 11 | `git_sha` and `device` per trial; `diverged`; `n_diverged`; `resumes` |
| 12 | `environment` and `jax_enable_x64` in the manifest |

`validate` flags a file whose version does not match the code reading it. `refresh` brings older
folders up to date where the change is derived, not measured.

### Statistics

The suite trains; the statistics come from `fabricpc.experiments`. `compare.planned_results` loads
finished trials into `PlannedMultiContrastResults`, and its `contrast_results()` gives the paired
t-test and Cohen's d on per-seed differences. `tests/test_bench_compare.py` checks that a trial
here trains exactly what the framework would train for the same seed.

On top of that (`fabricpc/bench/stats.py`, `fabricpc/bench/ci.py`, `compare.compare_family`):

| Quantity | Rule |
|---|---|
| Pairing | rows are paired on the seeds all of them ran successfully; the rest are listed as `unpaired_seeds`; fewer than two shared seeds is an error; rows must have the same epoch count |
| `ci95_low`, `ci95_high` | Student t interval with n − 1 degrees of freedom, for every mean and for each paired difference; no bootstrap (too narrow with few seeds) |
| `p_holm`, `significant_holm_05` | Holm's step-down adjustment over the family's contrasts (`stats.holm`); this is what the CLI and report call significant |
| `cohens_d`, `hedges_gz` | paired d_z, and d_z times 1 − 3/(4(n − 1) − 1) (`stats.hedges_gz`) |
| `p_equivalence`, `equivalent_holm_05` | paired TOST within `equivalence_margin` (`stats.tost_paired`), Holm-adjusted; margin 0.005 on accuracy metrics by default (`ACCURACY_MARGIN`), none on others; `--margin` sets it |
| Identical rows | difference 0 with p = 1, not NaN |
| Two rows from different families | p is reported uncorrected (`p_holm` NaN) |

A non-significant contrast is not reported as "the same"; only `equivalent_holm_05` supports that.

### The band and expected scores

`band.check_band` (`fabricpc/bench/band.py:51`) passes a row when

```
|mean - expected| <= max(floor, 2 * SE)
```

A verdict is given only for a full run: the row's own epochs, no caps, no tuned settings, at least
`MIN_VERDICT_TRIALS = 3` good seeds, and no failed or diverged seed. Anything else is "not
comparable". A FAIL makes the command exit non-zero. Every verdict says the rule awaits the
maintainers' sign-off.

Expected scores are in `fabricpc/bench/expected.py`: the mean and SE of each row's headline metric
from a full 10-seed run on a T4 GPU (commit 4a3ba05, 2026-12-06; `mnist-fcresnet128` a day later on
commit b9ec989, see `SOURCES`), for the ten families marked "yes" above. The floor is `allowed_miss(metric, se)`: the metric's own floor (0.005 for accuracy-like
metrics, 0.0005 for `reconstruction_mse`) or two SE of the reference run, whichever is larger,
because the reference mean is itself uncertain. These are the suite's own numbers: they say the
code still does what it did, not how good a method is.

### Safety features

| Risk | What the code does | Where |
|---|---|---|
| A crash or out-of-memory kills the other trials; peak memory leaks between trials | one child process per trial | `isolate.py` |
| A hung trial holds a queue forever | `FABRICPC_BENCH_TRIAL_TIMEOUT_S` stops it and records a failed trial | `isolate.py` |
| A killed process leaves a half-written trial file | trial files and the manifest are written to `.tmp` and renamed; a half-written trial file is read as a failed trial, not a crash | `manifest.write_json_atomic`, `isolate.py` |
| Two runs write one row folder | `<out>/<row>/.lock` with pid and host; a live holder on this host refuses the second run; a lock from a dead process or another host is taken over with a message | `lock.row_lock` |
| A resume mixes code or hardware | `--resume` refuses trials made by another commit or on another device; old trials that recorded neither are accepted | `runner.resume_conflicts` |
| A resume reuses the wrong trial | a trial counts as finished only if it is `ok` with the same requested epochs, caps and settings, and (with `--zoo`) its weights are on disk | `runner.finished_trial` |
| A resume deletes seeds | refused when the folder holds more trials than asked for | `__main__.py` |
| A blown-up run looks normal (argmax of NaN scores like guessing) | weights or headline score not finite: `diverged`, counted in the summary, no band pass | `runner._why_diverged` |
| A rehearsal's few-step trials mix with real results | `queue --rehearse` and a real queue refuse each other's `--out` | `queue.py` |
| An unstable settle | every PC row trains with `RateControl` (ePC target η·stiffness 1.0, sPC 1.8, probing every 50 updates); the rate only shrinks near the stability limit | `registry.py`, `methods.py` |

The manifest of a resumed run is the first run's; each restart adds a line to `resumes`.

### Queue, plans, probe and doctor

`queue` (`fabricpc/bench/queue.py`) runs a plan file of jobs in order. A job is a row or family with
optional `trials`, `epochs`, `zoo` and `note`; `defaults` fills gaps. Each job runs the normal
command line with `--resume` into `<out>/<job id>/`, so restarting the same command loses at most
the trial that was running. The queue rewrites `<out>/queue-status.json` at every job start and end
(pending, running, done, failed, skipped, interrupted, not selected) and, at the end, validates
every job folder and writes `report.md`. Flags: `--only`, `--continue-on-failure`, `--dry-run`,
`--validate-plan` (unknown ids, jobs that cannot get a verdict), `--probe`, `--rehearse` (every job
for 3 training steps, 2 seeds, 2 test batches).

Plans ship as package data (`pyproject.toml`, `[tool.setuptools.package-data]`):
`fabricpc/bench/plans/gpu_campaign.json`, `final_round.json` (what was left after the first nine
small families), and `gpu_deep_vgg.json` (VGG-7/9, with short sPC probes first).

`probe` builds a row, times a few steps and evaluation batches with the same code a trial uses,
counts two compiles per seed, adds the diagnostics and safety-net probes, and multiplies out the
hours and cost (`--price-per-hour`). It leaves out process start-up and recompiles, so it is a
floor. `doctor` checks Python, the devices (`--expect-gpu` makes a CPU-only JAX a failure), both
CUDA plugins installed at once, `XLA_FLAGS`, the datasets, free disk, uncommitted changes, and one
training step.

### validate and refresh

`writer.validate` lists every problem in a results folder: a missing manifest, a file without the
current schema version, a trial under the wrong row, a seed the manifest does not list, a summary or
CSV that disagrees with the trials (means are checked against the trial files), a missing recorded
checkpoint, a compare file made from other seeds than the rows now share. A failed trial is not a
problem; it is a recorded outcome.

`refresh OLD --out NEW` (`fabricpc/bench/refresh.py`) rewrites numbers the suite derives, not
measures: `compute` and `achieved_tflops` from today's FLOP counter (keeping the run's settling
steps and measured step time), checkpoint paths made relative, and `peak_memory_bytes` marked
`peak_memory_comparable: false` where there is no `step_memory`. It never edits the old folder,
refuses rows whose parameter or edge count no longer matches, rebuilds summaries and compare files
(with the margin they were made with), stamps the current schema, and records every change in a
`refresh` list. Measured values are copied unchanged; a measured time cannot be refreshed.

### Report, trend, regress and CI

`report` (`fabricpc/bench/report.py`) reads any nested results folder and writes, per family: the
metric with SE and CI, step time and slowdown against backprop, band verdict, PC-likeness (ePC
regime bands, cosine to backprop); a cost table (PC over backprop FLOPs, TFLOP/s, step memory,
compile time, a text learning curve); the contrasts with p, Holm p, g_z and a yes/no; an
accuracy-against-depth table for depth rows; provenance; any `NOTES.md`; and what it skipped.
sPC step times measured before the timing fix (`timing_version` below `measure.TIMING_VERSION`) are
listed. It never stops on a messy folder.

`trend` (`fabricpc/bench/trend.py`, issue #54) appends one line per row per run to
`<history>/<row>.jsonl`. `check` takes one number per night (the median over seeds), divides step
times by the night's `speed_test_ms`, compares only like with like (device, XLA flags, metric,
epochs, caps), keeps a frozen baseline of the last `WINDOW = 10` nights without an alarm (at least
`MIN_BASELINE = 5`), and alarms when `IN_A_ROW = 2` nights are each worse by a practical amount and
by more than twice the baseline's robust spread, or at once on a failed seed or a non-finite number.

`regress` (`fabricpc/bench/regress.py`) runs two seeds each of `mnist-mlp-*` (half an epoch,
accuracy at least 0.85), `mnist-autoencoder-*` (half an epoch, MSE at most 0.055) and
`patterns64-hopfield-*` (full row, `bit_accuracy_lift_p20` at least 0.10). The lines were set from
real runs with a wide margin; `MEASURED` in the same file holds those runs.

CI: `.github/workflows/test.yml` has a `bench-smoke` job that runs `smoke`, `validate`, `regress`
and `validate` on every push. `.github/workflows/nightly.yml` (issue #53) installs every extra
with the newest JAX, runs `doctor`, the full test suite, `examples/mnist_demo.py`, `regress` and
`validate`, then `trend add` and `trend check` against a history kept on a dedicated git branch,
and opens or comments on an issue when a night fails. Full rows are never run in CI.
`tests/test_doc_commands.py` checks every `python -m fabricpc.bench` command shown in the user
guides and the README against the real command line.

### Tune

`tune` (`fabricpc/bench/tune.py`) searches `lr_scale` (all rows), `eta_infer` and `infer_steps`
(PC rows) with Optuna's TPE sampler. Each try is a normal `run_trial` on 90% of the training set,
scored on the held-out 10% (`fabricpc/bench/splits.py`); the test set is never read. The row's own
settings are the first try. A family is tuned row by row with the same budget, seed and held-out
data. `--min-settled F` keeps only ePC settings whose settled fraction ends at F or above. Output is
`<row id>.json` plus a study folder; a run takes it with `--settings DIR` and records it in the
manifest and every trial. A tuned run gets no band verdict against the untuned expected score.
`patterns64-hopfield` and `fashionmnist-continual` cannot be tuned yet (no held-out split).

### Cycles

`cycles` (`fabricpc/bench/cycles.py`, issue #64) trains weights on two looped MNIST graphs, then
settles them by unrolling with ePC, by one ePC visit refined with sPC, and with plain sPC, and
reports matmuls per sample, time and accuracy to land within 1% of the energy of a long sPC settle.
It writes `cycles.json` and `cycles.md`, and with `--trials N` one `cycles-trial<i>.json` per seed,
resumable. First runs are in `docs/reports/cycles_refine_vs_unroll.md`; they do not pick a default.

### Model zoo

`--zoo DIR` saves each trial's params with Orbax's `StandardCheckpointer` under
`zoo/<row id>/trial<i>/`, with a JSON sidecar (`fabricpc/bench/zoo.py`). `zoo.load_params` loads them
back using the row's model factory as the template. The trial records the checkpoint path relative
to the results folder, and the summary lists every checkpoint with its seed. The queue puts each
job's zoo in `<out>/<job id>/zoo/`. The library's own checkpoint module
(`docs/dev_plans_archive/model_checkpointing.md`) is not on this base; when it lands, `zoo.py` should
become a thin wrapper around it.

## Decisions and alternatives considered

Each entry gives the choice, the alternatives with pros and cons, and the evidence. Where no record
shows an alternative was weighed at the time, it is marked "an alternative".

**Rows as frozen Python dataclasses.**
- Chosen: `BenchmarkRow` in Python. Pro: type-checked, testable, a model factory is real code. Con:
  a new row needs Python, not a config file.
- Rejected: rows as YAML files (v0.2 plan). Pro: editable without code. Con: model construction
  re-encoded as strings, untyped, harder to test.
- The v0.2 plan also proposed YAML overrides for hyperparameters. They were not built; `--settings`
  (JSON written by `tune`) and `--set NAME=VALUE` cover the three settings that are tuned.

**One process per trial.**
- Chosen: a child process per trial (`isolate.py`), with `--in-process` kept as an option. Pro: a fresh JAX memory pool per trial, and a hard crash loses one trial. Con: process
  start-up and a compile per trial.
- Rejected: all trials in one process, as `PlannedMultiContrastExperiment.run()` does. Pro: one
  compile. Con: peak memory after the first trial is meaningless and one crash loses the run.

**Statistics from the experiment framework, training in the suite.**
- Chosen: the suite trains; `compare.planned_results` loads trial files into
  `PlannedMultiContrastResults`. Pro: the framework's tests apply, and a test shows a trial here
  trains what the framework would. Con: the suite must keep its seed rule and arm construction in
  step with the framework's (`compare.arm_for_row`).
- Rejected: `PlannedMultiContrastExperiment.run()` as is. It trains every arm in one process and
  records only the task metric and wall time (`compare.py` docstring).
- Considered and left open in the v0.2 plan: subclass it with a subprocess hook. Pro: one code path.
  Con: changes the framework for the suite's needs. Loading finished trials made it unnecessary.

**Plain JSON files, no tracking service.**
- Chosen: JSON per trial plus a manifest, `validate`, `report`. Pro: no new dependency or server; the
  files are the citation. Con: no dashboard; comparisons across runs need `report` or `trend`.
- Rejected: Hydra, MLflow or W&B (v0.2 plan). Con: new dependencies with their own state; Aim
  already exists for dashboards.
- Deferred: containers as the reproducibility unit (v0.2 plan). Pro: pins the whole system. Con:
  adds a build system the maintainers do not use today.

**A band, not bitwise agreement.**
- Chosen: `|mean − expected| <= max(floor, 2·SE)`, verdict only on full runs with at least 3 good
  seeds and none failed. Pro: noisy rows widen on their own; a survivor-only sample is not judged.
- Rejected: bitwise reproducibility. Not achievable under XLA's production settings; issue #59
  forbids claiming it.
- An alternative: a fixed band. Simpler, but either too tight for noisy rows or too loose for
  quiet ones. The floor also takes two SE of the reference run (`expected.allowed_miss`), since a
  10-seed mean is itself uncertain.

**Expected scores from the suite's own runs.**
- Chosen: `expected.py` from full 10-seed runs of this code. Pro: the same recipe, data and seeds.
  Con: they cannot say a method is good, only that the code did not change.
- Rejected: pcx's published numbers (arXiv 2407.01163) as targets. The rows do not run pcx's best
  methods (nudging) and some settings differ; pcx figures are quoted in the row modules as context
  only (`cifar100.py`, `tinyimagenet.py`).

**One optimizer for the three rows of a family.**
- Chosen: one optimizer per family, tested. Pro: a difference comes from the learning rule.
  Con: a method may run with settings tuned for another; `cifar100-vgg5-backprop` changed from
  pcx's separate backprop settings to the shared ones on 2026-10-11 (benchmark guide).
- The answer to that con is `tune`: each method gets its own best settings for the same search
  effort, on held-out training data.

**Seeds.** Default 10, minimum 3 for a verdict (`DEFAULT_TRIALS`, `MIN_VERDICT_TRIALS`). An
alternative is pcx's 5 seeds (noted in the v0.2 plan): half the cost, but wider intervals and a
looser band. `--preset fast` (3 seeds) covers quick runs.

**Comparisons and multiple testing.**
- Chosen: paired t-test per contrast, Holm over the family, Hedges' g_z, TOST for equivalence, t
  intervals. Pro: three contrasts at 5% each would give about a 14% chance of a false
  "significant" (`stats.py`); "no difference" is not evidence of a match.
- An alternative: bootstrap intervals. Rejected in `ci.py`: too narrow with fewer than about ten
  seeds.

**Trend: one median per night and a speed test.**
- Chosen: the rule in `trend.py`. Evidence in the benchmark guide and `tests/test_bench_trend.py`:
  in a simulation without a speed test, a Welch test of two night medians against ten raised a
  false alarm in 53% of weeks at 10% noise, against 32% for the chosen rule. The first version
  pooled every seed as a sample and raised a false alarm in every simulated week at 10% noise.
- Rejected: a Welch test (suggested in issue #54). `fabricpc.experiments.welch_ttest` was added and
  kept.

**Two FLOP counts.**
- Chosen: keep the nominal hand count (`2·E·T + E` for PC, `3·E` for backprop, the convention of
  issue #59) and XLA's compiled count, and use XLA's for `achieved_tflops`. Pro: the nominal count
  matches the issue; XLA's count matches what runs (`xla_flops.py` gives the gaps: 8 times too high
  on the MNIST MLP sPC row, 13% high on VGG-5 sPC, 26 to 37% low on the transformers).
- An alternative: the hand count only. Simpler, but wrong in both directions.

**Step memory, not peak memory.**
- Chosen: `step_memory` from XLA's memory analysis of the compiled step. Peak memory is kept but
  marked: on GPU it is mostly compile scratch space and comes out the same for every algorithm.

**Timing the step `train()` runs.**
- Chosen: `measure.training_step` donates inputs and drops the settled state, like `train()`.
- Rejected after use: timing `make_train_step`, which returns the settled state and made sPC's step
  about twice as slow. `timing_version` marks trials measured the old way, and the report lists
  them.

**Graph layout for sPC.**
- Chosen: one PC node per conv block (`ConvPoolNode`, `create_vgg(fuse_pool=True)`), and a lean
  ResNet-18 (`ConvResidualNode`, `build_resnet18(lean=True)`) as an extra family. Rejected: a
  separate `MaxPool` node per block, which doubled VGG-5's latent layers and left sPC far below the
  fused layout on CIFAR-10 (benchmark guide, "A note on graph layout"). The plain ResNet-18 rows are
  kept unchanged next to the lean ones.

**Resume refuses mixed code and hardware.**
- Chosen: refuse, and tell the user to use a new `--out`. Pro: a row's mean and step time describe
  one commit on one card. Con: a code fix mid-campaign needs a new folder.
- An alternative: allow and record. The mean would then describe no single piece of code.

**The lock takes over locks from other hosts.** `lock.py` explains: a lock from another host cannot
be checked, and results folders are copied between machines far more often than two machines write
one folder live.

**Model zoo on Orbax directly.** Chosen: `StandardCheckpointer` on the params, params only. Pro: no
wait for a library module that is not on this base, and a bit-for-bit reload. Con: a second save
path until the library's checkpoint module lands, at which point `zoo.py` should wrap it. The v0.2
plan's question, whether to store optimizer state, was settled as params only.

**Forward-pass scores for text rows.** A settled PC text row sees later tokens through the settle,
so its settled perplexity is not a next-token score. The transformer rows are judged on
`forward_perplexity` from one plain forward pass (benchmark guide).

## Migration inventory

### Library changes outside `fabricpc/bench`

From `git diff --stat 8406e6a...HEAD -- fabricpc ':!fabricpc/bench'` and the `[Unreleased]` section
of `CHANGELOG.md`.

| Change | Files (under `fabricpc/`) | Kind | Tests that pin it |
|---|---|---|---|
| `create_vgg`, `vgg_channels` (VGG-5/7/9, `fuse_pool`) | `models/vgg.py`, `models/__init__.py` | added | `tests/test_vgg.py` |
| `build_resnet18`, `make_residual_block` (with `lean=`) moved from the demo into the library | `models/resnet.py`, `models/__init__.py` | moved | `tests/test_resnet.py`, `tests/test_conv_residual.py` |
| `ConvPoolNode` | `nodes/convolutional.py`, `nodes/__init__.py` | added | `tests/test_vgg.py` |
| `ConvResidualNode` | `nodes/conv_residual.py`, `nodes/__init__.py` | added | `tests/test_conv_residual.py` |
| `MlpResidualNode`; `create_deep_transformer(fuse_mlp=, use_mupc=)` | `nodes/transformer_v2.py`, `models/transformer.py` | added; defaults unchanged | `tests/test_transformer_fused_mlp.py`, `tests/test_review_fixes.py` |
| `AugmentedImageLoader`, `TinyImageNetLoader` | `utils/data/dataloader.py`, `utils/data/tinyimagenet.py`, `utils/data/__init__.py` | added | `tests/test_augmented_loader.py`, `tests/test_tinyimagenet_loader.py` |
| `InferenceRateController` | `training/rate_control.py`, `training/__init__.py` | added (issue #72) | `tests/test_rate_control.py` |
| `train(..., structure_callback=)` | `training/trainer.py` | added; the default None keeps the old path | `tests/test_rate_control.py` |
| `top_k_accuracy` | `training/metrics.py` | added | `tests/test_bench_tinyimagenet.py` |
| `latent_curvature`, `make_latent_curvature` | `core/latent_curvature.py` | added | `tests/test_latent_curvature.py` |
| `welch_ttest`, `TwoSampleTestResult` | `experiments/statistics.py`, `experiments/__init__.py` | added | `tests/test_bench_trend.py` |
| `EPCInference.regime` and `weighted_relaxed_fraction(..., shift=)` count `latent_decay` | `core/inference_epc.py`, `core/epsilon_spectrum.py` | behaviour change only when `latent_decay` is set | `tests/test_review_fixes.py` |
| `IdentityNode` and `SkipConnection` raise on an activation other than `IdentityActivation` | `nodes/identity.py`, `nodes/skip_connection.py` | behaviour change (was silently ignored) | `tests/test_review_fixes.py` |
| `RegimeProbe` finds the one ePC segment of an `InferenceSchedule`; raises on several, and under `algorithm="pc"` with no ePC solver | `training/regime_probe.py` | behaviour change (issue #74; was empty regime columns) | `tests/test_regime_probe.py` |

Outside the library: `pyproject.toml` ships `fabricpc/bench/plans/*.json` as package data; a
`bench-smoke` job in `.github/workflows/test.yml`; `.github/workflows/nightly.yml`;
`scripts/lightning/make_job.sh` and `fetch_results.sh` (a cloud job builder and fetcher);
`scripts/regime_band_study.py` with `docs/reports/regime_band_mnist_mlp.md` (issue #73); user
guides 18 and 19, and small edits to guides 12, 16 and 17.

### Call sites moved

- `examples/resnet18_cifar10_demo.py` now imports `build_resnet18` from `fabricpc.models`, so the
  demo and the benchmark rows build the same graph. The demo skips `--track_regime` for sPC, because
  `RegimeProbe` now raises there instead of writing empty columns.
- No caller in `fabricpc/` or `examples/` passes a non-identity activation to `IdentityNode` or
  `SkipConnection`, so the new check needed no call-site change.

### What a library user has to do

- Code that passes an activation other than `IdentityActivation` to `IdentityNode` or
  `SkipConnection` now fails at build time. Move the activation to the node that computes
  something (for example `Linear`); the old code ignored it anyway.
- Code that uses `RegimeProbe` with `algorithm="pc"` on a graph with no `EPCInference` now gets a
  `ValueError` at the first update. Pass `inference=` or use the probe only on ePC or backprop runs.
  With a schedule that has several ePC segments, pass `inference=` to pick one.
- ePC regime labels on a solver with `latent_decay` above 0 can change, since the decay now counts.
- Nothing else changes for existing callers: every other change is a new name or a new argument
  whose default keeps the old behaviour.

No compatibility shims or dual-mode flags were added.

### Tests for the suite itself

`tests/test_bench_*.py` (47 files) cover each module. The ones that pin the design's promises:
`test_bench_compare.py` (a trial trains what the framework trains; pairing rules; Holm),
`test_bench_registry.py` (id format, ten seeds, one optimizer per family, safety net on PC rows),
`test_bench_band.py`, `test_bench_expected.py`, `test_bench_safe_runs.py` (commit and device
checks, divergence, atomic writes, time limit), `test_bench_one_writer.py` (lock, rehearsal
separation), `test_bench_manifest.py`, `test_bench_writer.py`, `test_bench_refresh.py`,
`test_bench_trend.py`, `test_bench_queue.py`, `test_bench_without_extras.py` (`list` and `--dry-run`
without the optional extras).

## Verification

- `python -m fabricpc.bench list` prints the 57 rows and 19 families.
- The `bench-smoke` CI job runs `smoke`, `regress` and `validate` on every push.
- Expected scores: produced by full runs as described in `fabricpc/bench/expected.py`; any later
  full run of those rows is checked against them by the band.
- `regress` lines: the runs that set them are in `MEASURED`, `fabricpc/bench/regress.py`.

This document quotes no accuracy or timing of its own. Measured results belong in a results folder
with its manifest, read through `report`.

## Known limits and open questions

- **Expected scores for ten families only.** `mnist-mlp`, `fashionmnist-mlp`, `mnist-autoencoder`,
  `patterns64-hopfield`, `fashionmnist-continual` and `mnist-fcresnet8` to `-128` have them. The
  larger families (`cifar10-vgg5`, `cifar100-vgg5`, `tinyimagenet-vgg5`, both transformer families,
  `cifar10-resnet18`, `cifar10-resnet18lean`, `cifar10-vgg7`, `cifar10-vgg9`)
  have rows but no expected score, so they get no verdict until a full run sets
  one. `fabricpc/bench/plans/final_round.json` and `gpu_deep_vgg.json` list that work.
- **Depth.** The rows past 100 layers are the fully connected MNIST ResNets, up to 128 blocks. There
  is no convolutional or transformer row deeper than 100 layers yet.
- **The optimizer is not in the result files.** A row's optimizer is fixed by the commit and the row
  id, and the files record both, but `describe_row` does not write the optimizer or its settings
  into `manifest.json`. A reader has to look at the code at that commit.
- **Rows are Python, not config files.** Adding or changing a row needs code, by design (see above).
- **The band rule awaits sign-off.** The rule and the 0.005 equivalence margin are proposals; every
  verdict says so.
- **VGG-7/9 layouts.** They are this suite's own layouts and differ from pcx's VGG-7 paddings; at
  8 settling steps sPC's update matched backprop's only in the top few conv layers on one batch at
  init (`rows_deep_convnets.py`). They need confirmation, and a settle setting, before a full run.
- **Hopfield rows** are trained one-layer denoisers, not yet a test of attractor recall
  (`rows_hopfield.py`).
- **Continual-learning rows** are inspired by Song et al. (2024), not a replication; the
  differences are listed in `continual.py`.
- **XLA flags** are recorded raw (`xla_flags`) until the library ships named flag profiles (issue
  #50 in the v0.2 plan).
- **Model zoo** stores params only and uses Orbax directly until the library checkpoint module lands.
- **Cycles** does not yet pick a default between unrolling and refining.
- **Probe** estimates are a floor: process start-up and recompiles after a rate change are not
  counted.
- **Trend** has no real nightly history yet; which line of the guide's simulation table applies is
  still to be seen.
- **Nightly GPU leg** waits for GPU runners (issue #52, `nightly.yml`).
