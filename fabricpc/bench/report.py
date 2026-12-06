"""One readable page for a whole results folder.

    python -m fabricpc.bench report <results_root> [--out report.md]
                                                   [--format md|html]

A results root holds one folder per run, often nested (a Lightning job
folder with several families inside). A "family folder" is any folder with
row folders in it (``<row>/summary.json``, ``manifest.json``, ``trials.csv``
or ``trial*.json``) or ``compare-*.json`` files next to them. For each one
the page shows:

- a table of rows: algorithm, seeds, the family's metric as mean ± SE (and
  the 95% interval when the summary has one), step time, slowdown against
  the backprop row, the band verdict, and how PC-like the runs ended up
  (ePC regime bands over the seeds, and the cosine between PC's weight
  update and backprop's),
- the cost of each row: PC's matmuls per update over backprop's, achieved
  TFLOP/s, the compiled step's memory, compile time, and the learning curve
  averaged over seeds as a one-line text chart,
- the paired comparisons, with the p-value, the Holm-adjusted p-value, the
  effect size (Hedges' g_z) and a plain yes/no on the adjusted p,
- where the numbers came from (git sha, hardware, date), and
- any NOTES.md in that folder, quoted.

Real results folders are messy: old compare files, rows with one trial and
no summary, logs from debugging sessions. The report never stops on those.
It reads what it can and says what it skipped.
"""

from collections import Counter
import csv
import datetime
import html
import json
import math
import re
import statistics
from pathlib import Path

from fabricpc.bench.methods import DISPLAY_ORDER
from fabricpc.bench.numfmt import fmt_num, spread_decimals
from fabricpc.bench.stats import holm
from fabricpc.bench.summary import regime_summary

ROW_FILES = ("summary.json", "manifest.json", "trials.csv")
SKIP_DIRS = {"zoo", "__pycache__"}
ALGORITHMS = DISPLAY_ORDER  # baseline first
NOTES_MAX_LINES = 60
BAND_WORDS = {
    "pass": "PASS",
    "fail": "FAIL",
    "no_reference": "no reference",
    "not_comparable": "not comparable",
}


# ---------------------------------------------------------------- scanning


def _is_row_dir(path: Path) -> bool:
    if path.name in SKIP_DIRS or not path.is_dir():
        return False
    return any((path / f).exists() for f in ROW_FILES) or any(path.glob("trial*.json"))


def _subdirs(path: Path):
    try:
        kids = sorted(p for p in path.iterdir() if p.is_dir())
    except OSError:
        return []
    return [p for p in kids if p.name not in SKIP_DIRS and not p.name.startswith(".")]


def _read_json(path: Path, notes: list):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        notes.append(f"could not read `{path.name}` ({type(e).__name__})")
        return None


def _algorithm_of(row_id: str) -> str:
    """Guess the algorithm from the row id when no file says it."""
    for part in reversed(row_id.split("-")):
        if part in ALGORITHMS:
            return part
    return "?"


def _family_of(row_id: str) -> str:
    """The part of a row id before its algorithm: mnist-mlp-spc -> mnist-mlp."""
    parts = row_id.split("-")
    for i in range(len(parts) - 1, 0, -1):
        if parts[i] in ALGORITHMS:
            return "-".join(parts[:i])
    return row_id


def _registry_metric(row_id: str):
    try:
        from fabricpc.bench.registry import ROWS
    except Exception:  # the report should work even if the registry cannot load
        return None
    row = ROWS.get(row_id)
    return row.metric if row is not None else None


def _ci(stats: dict):
    """A 95% interval from a metric's stats, in any of the shapes we have used."""
    pairs = []
    for key in ("ci95", "ci"):
        value = stats.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            pairs.append((value[0], value[1]))
        if isinstance(value, dict):
            pairs.append((value.get("low"), value.get("high")))
    for low, high in (("ci_low", "ci_high"), ("ci95_low", "ci95_high")):
        pairs.append((stats.get(low), stats.get(high)))
    # With one seed there is no interval and summary.py writes null for it.
    for low, high in pairs:
        if isinstance(low, (int, float)) and isinstance(high, (int, float)):
            return float(low), float(high)
    return None


def _mean_se(values):
    if not values:
        return None, None
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else None
    return mean, se


def _from_trials(row_dir: Path, notes: list):
    """(n, n_failed, {metric: [values]}, [step ms]) from trials.csv or trial files."""
    records = []
    csv_path = row_dir / "trials.csv"
    if csv_path.exists():
        try:
            with csv_path.open(newline="") as f:
                records = list(csv.DictReader(f))
        except (OSError, csv.Error) as e:
            notes.append(f"could not read `trials.csv` ({type(e).__name__})")
    if not records:
        for path in sorted(row_dir.glob("trial*.json")):
            data = _read_json(path, notes)
            if isinstance(data, dict):
                flat = dict(data.get("metrics") or {})
                flat.update(status=data.get("status"))
                flat.update(step_time_ms=data.get("step_time_ms"))
                records.append(flat)
    ok = [r for r in records if r.get("status") == "ok"]
    values = {}
    for r in ok:
        for key, value in r.items():
            try:
                values.setdefault(key, []).append(float(value))
            except (TypeError, ValueError):
                continue
    steps = values.pop("step_time_ms", [])
    return len(ok), len(records) - len(ok), values, steps


def _read_trials(row_dir: Path, notes: list) -> list:
    trials = []
    for path in sorted(row_dir.glob("trial*.json")):
        data = _read_json(path, notes)
        if isinstance(data, dict):
            trials.append(data)
    return trials


SPARK = "▁▂▃▄▅▆▇█"
SPARK_WIDTH = 20  # at most this many characters per curve
# The commit that made timing measure the step train() runs; sPC step times
# from before it are about twice too slow (see the guide).
TIMING_FIX = "2026-10-10"


def _curve_cell(trials: list, metric) -> str:
    """The learning curve, averaged over seeds, as a one-line text chart."""
    by_epoch: dict = {}
    for t in trials:
        if t.get("status", "ok") != "ok":
            continue
        for point in t.get("curve") or []:
            value = point.get(metric) if isinstance(point, dict) else None
            if isinstance(value, (int, float)) and value == value:
                by_epoch.setdefault(point.get("epoch"), []).append(value)
    if len(by_epoch) < 2:
        return "-"
    means = [statistics.fmean(v) for _, v in sorted(by_epoch.items())]
    first, last = means[0], means[-1]
    if len(means) > SPARK_WIDTH:  # average neighbouring epochs down to the width
        edges = [round(i * len(means) / SPARK_WIDTH) for i in range(SPARK_WIDTH + 1)]
        means = [statistics.fmean(means[a:b]) for a, b in zip(edges, edges[1:])]
    low, high = min(means), max(means)
    span = (high - low) or 1.0
    bars = "".join(SPARK[round((m - low) / span * (len(SPARK) - 1))] for m in means)
    return f"{bars} {fmt_num(first, 2, sig=2)} → {fmt_num(last, 2, sig=2)}"


def _timed_before_fix(trials: list) -> bool:
    """True when a trial's step time was measured before the timing fix.

    A trial's ``timing_version`` says so directly. Older files have none;
    for them, schema 4 (an hour after the fix) or later means after it, and
    no schema or an older one counts as before (schema-3 runs from that hour
    are flagged too: nothing in them tells them apart). A refreshed trial
    keeps its first schema version in its refresh record.
    """
    from fabricpc.bench.measure import TIMING_VERSION

    for t in trials:
        timing = t.get("timing_version")
        if isinstance(timing, int):
            if timing < TIMING_VERSION:
                return True
            continue
        version = t.get("schema_version")
        for record in t.get("refresh") or []:
            for change in record.get("changes") or []:
                if change.get("field") == "schema_version":
                    version = change.get("old")
                    break
            else:
                continue
            break
        if not isinstance(version, int) or version < 4:
            return True
    return False


def _pc_likeness(trials: list, notes: list) -> str:
    """How PC-like the row's runs ended up, from its trial files.

    Read from the trials rather than summary.json, so folders written
    before the summary carried it show it too.
    """
    try:
        reg = regime_summary(trials)
    except (KeyError, TypeError, ValueError):
        notes.append("could not read the regime from the trial files")
        return "-"
    parts = []
    epc = (reg.get("epc_regime") or {}).get("final")
    if epc:
        for band, k in sorted(epc["bands"].items(), key=lambda kv: -kv[1]):
            parts.append(f"{band} {k}/{epc['n']}")
        if epc.get("f_weighted"):
            parts.append(f"settled fraction {epc['f_weighted']['mean']:.2f}")
    align = (reg.get("backprop_alignment") or {}).get("final")
    if align:
        parts.append(f"cos {align['mean_cos']['mean']:.2f}")
    return ", ".join(parts) or "-"


def load_row(row_dir: Path, metric=None) -> dict:
    """Everything the report needs about one row, never raising."""
    notes = []
    row = {"id": row_dir.name, "notes": notes, "stats": {}, "step_ms": None}
    manifest = (
        _read_json(row_dir / "manifest.json", notes)
        if (row_dir / "manifest.json").exists()
        else None
    )
    row["manifest"] = manifest if isinstance(manifest, dict) else {}
    summary = (
        _read_json(row_dir / "summary.json", notes)
        if (row_dir / "summary.json").exists()
        else None
    )
    info = row["manifest"].get("row") or {}
    if isinstance(summary, dict) and summary.get("metrics"):
        row["algorithm"] = summary.get("algorithm") or _algorithm_of(row_dir.name)
        row["n"] = summary.get("n_ok")
        row["n_failed"] = summary.get("n_failed", 0)
        row["stats"] = {
            k: v for k, v in summary["metrics"].items() if isinstance(v, dict)
        }
        step = (summary.get("timing") or {}).get("step_time_ms") or {}
        row["step_ms"] = step.get("mean")
        row["band"] = summary.get("band") or {}
    else:
        n, n_failed, values, steps = _from_trials(row_dir, notes)
        notes.append("no summary.json; numbers are from the trial files")
        row["algorithm"] = info.get("algorithm") or _algorithm_of(row_dir.name)
        row["n"], row["n_failed"], row["band"] = n, n_failed, {}
        for name, vals in values.items():
            if name in ("trial", "seed", "num_epochs", "n_params"):
                continue
            mean, se = _mean_se(vals)
            row["stats"][name] = {"mean": mean, "se": se, "n": len(vals)}
        row["step_ms"] = _mean_se(steps)[0]
    row["metric"] = _pick_metric(row, metric)
    trials = _read_trials(row_dir, notes)
    row["failed_seeds"] = [
        t.get("seed") for t in trials if t.get("status", "ok") != "ok"
    ]
    row["diverged_seeds"] = [
        t.get("seed")
        for t in trials
        if t.get("status", "ok") == "ok" and t.get("diverged")
    ]
    row["pc_like"] = _pc_likeness(trials, notes)
    row["curve"] = _curve_cell(trials, row["metric"])
    row["cost"] = _cost(summary if isinstance(summary, dict) else {})
    if row["algorithm"] == "spc" and _timed_before_fix(trials):
        notes.append(
            f"step time timed before the {TIMING_FIX} fix: sPC steps were "
            "measured about twice too slow; rerun the row to re-measure"
        )
    return row


def _cost(summary: dict) -> dict:
    """What one update costs, from the summary (empty for older folders)."""
    timing = summary.get("timing") or {}
    compute = summary.get("compute") or {}
    memory = summary.get("step_memory") or {}

    def mean(key):
        value = (timing.get(key) or {}).get("mean")
        return value if isinstance(value, (int, float)) else None

    # XLA's count of what really runs when the run made one; older runs
    # only have the hand count, marked nominal in the table.
    xla = compute.get("xla_pc_to_backprop_ratio")
    return {
        "ratio": xla if xla is not None else compute.get("pc_to_backprop_ratio"),
        "ratio_nominal": xla is None and "pc_to_backprop_ratio" in compute,
        "tflops": mean("achieved_tflops"),
        "compile_s": mean("compile_time_s"),
        "memory_mb": (
            memory["total_bytes"] / 1e6
            if isinstance(memory.get("total_bytes"), (int, float))
            else None
        ),
    }


def _pick_metric(row: dict, wanted):
    choices = [
        _registry_metric(row["id"]),
        wanted,
        (row.get("band") or {}).get("metric"),
        "accuracy",
    ]
    for name in choices:
        if name and name in row["stats"]:
            return name
    return next(iter(sorted(row["stats"])), None)


def _equivalence_cell(c: dict) -> str:
    """Whether a contrast showed the two rows match within its margin."""
    margin, same = c.get("equivalence_margin"), c.get("equivalent_holm_05")
    if not margin or same is None:
        return "-"
    return f"yes, within ±{margin:g}" if same else f"not shown at ±{margin:g}"


def load_compares(family_dir: Path, notes: list) -> list:
    """Every contrast in the folder's compare-*.json files, old or new shape."""
    found = []
    for path in sorted(family_dir.glob("compare-*.json")):
        data = _read_json(path, notes)
        if not isinstance(data, dict):
            continue
        if "contrasts" in data:  # a whole family: several contrasts
            for c in data.get("contrasts") or []:
                if isinstance(c, dict):
                    found.append(
                        {
                            **c,
                            "metric": data.get("metric"),
                            "equivalence_margin": data.get("equivalence_margin"),
                            "unpaired_seeds": data.get("unpaired_seeds") or {},
                            "family_file": True,
                            "file": path.name,
                        }
                    )
        elif "row_a" in data:  # older, one pair per file
            found.append(
                {
                    **data,
                    "arm_a": data["row_a"],
                    "arm_b": data.get("row_b"),
                    "file": path.name,
                }
            )
        else:
            notes.append(f"`{path.name}` is not a compare file this report knows")
    return _one_answer_each(found, notes)


def _one_answer_each(contrasts: list, notes: list) -> list:
    """Each pair and metric once, the family's own comparison first.

    A two-row compare and the family compare can sit in one folder and
    pair on different seeds (one drops a seed the other keeps), which
    would print two different answers to the same question.
    """
    kept, seen = [], {}
    for c in sorted(contrasts, key=lambda c: not c.get("family_file")):
        key = (c.get("arm_a"), c.get("arm_b"), c.get("metric"))
        if key in seen:
            notes.append(
                f"`{c['file']}` compares {key[0]} and {key[1]} again "
                f"(on {c.get('n', '?')} seeds); the one from `{seen[key]}` is shown"
            )
            continue
        seen[key] = c["file"]
        kept.append(c)
    return kept


def _scan(folder: Path, root: Path, families: list, others: list) -> bool:
    """Find family folders under ``folder``. True if any were found."""
    kids = _subdirs(folder)
    rows = [k for k in kids if _is_row_dir(k)]
    has_compare = any(folder.glob("compare-*.json"))
    found = False
    if rows or has_compare:
        families.append((folder, rows))
        found = True
    for kid in kids:
        if kid in rows:
            continue
        if _scan(kid, root, families, others):
            found = True
        elif folder == root:
            n = sum(1 for p in kid.rglob("*") if p.is_file())
            others.append(f"`{kid.relative_to(root).as_posix()}/`: {n} files, skipped")
    if found and not (rows or has_compare) and folder != root:
        # e.g. a job folder with a stray result file next to its families
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            rel = path.relative_to(root).as_posix()
            others.append(f"`{rel}`: loose file, not read")
    return found


# ---------------------------------------------------------------- building


def _fmt(x, digits=4):
    return fmt_num(x, digits)


def _metric_cell(stats: dict):
    if not stats or stats.get("mean") is None:
        return "-"
    # One count of decimals for the whole cell, enough to show two digits
    # of the spread: a small score keeps its spread instead of "± 0.0000".
    se = stats.get("se")
    d = spread_decimals(stats["mean"], se)
    text = fmt_num(stats["mean"], decimals=d)
    if se is not None:
        text += f" ± {fmt_num(se, decimals=d)}"
    ci = _ci(stats)
    if ci:
        text += f" [{fmt_num(ci[0], decimals=d)}, {fmt_num(ci[1], decimals=d)}]"
    return text


def _band_cell(band: dict) -> str:
    status = band.get("status")
    word = BAND_WORDS.get(status, status or "-")
    if status == "not_comparable" and band.get("reason"):
        word += f": {band['reason']}"  # it is not always a short run
    return word


def _seeds_cell(row: dict) -> str:
    """How many seeds are in the numbers, and which ones are not or blew up."""
    text = str(row["n"]) if row["n"] is not None else "-"
    if row.get("n_failed"):
        text += f" (+{row['n_failed']} failed)"
    for seeds, word in (
        (row.get("failed_seeds"), "failed"),
        (row.get("diverged_seeds"), "diverged"),
    ):
        if seeds:
            names = ", ".join(str(s) for s in seeds)
            text += f"; seed{'s' if len(seeds) > 1 else ''} {names} {word}"
    return text


def _short(arm: str, rows: dict) -> str:
    row = rows.get(arm)
    return row["algorithm"] if row else _algorithm_of(arm) if arm else "?"


def _family_blocks(folder: Path, row_dirs: list, root: Path) -> list:
    notes = []
    contrasts = load_compares(folder, notes)
    metric = next((c.get("metric") for c in contrasts if c.get("metric")), None)
    rows = {d.name: load_row(d, metric) for d in row_dirs}
    title = folder.relative_to(root).as_posix() if folder != root else folder.name
    blocks = [("h", 2, title)]

    # A folder can hold several model families (say mnist-mlp and
    # fashionmnist-mlp), so each row is timed against its own backprop row.
    bp_ms = {
        _family_of(r["id"]): r["step_ms"]
        for r in rows.values()
        if r["algorithm"] == "backprop"
    }
    table = []
    for row in rows.values():
        m = row["metric"]
        base = bp_ms.get(_family_of(row["id"]))
        slow = f"{row['step_ms'] / base:.2f}x" if row["step_ms"] and base else "-"
        band = row.get("band") or {}
        table.append(
            [
                row["algorithm"],
                row["id"],
                _seeds_cell(row),
                m or "-",
                _metric_cell(row["stats"].get(m) if m else None),
                _fmt(row["step_ms"], 2),
                slow,
                _band_cell(band),
                row["pc_like"],
            ]
        )
    if table:
        head = ["algorithm", "row", "seeds", "metric", "mean ± SE [95% CI]"]
        head += ["step ms", "vs backprop", "band", "PC-likeness at end"]
        blocks.append(("table", head, table))
        blocks.append(("h", 3, "Cost and learning"))
        cost = []
        for row in rows.values():
            c = row["cost"]
            ratio = c["ratio"]
            cost.append(
                [
                    row["id"],
                    (
                        f"{ratio:.2f}x" + (" (nominal)" if c["ratio_nominal"] else "")
                        if isinstance(ratio, (int, float)) and ratio == ratio
                        else "-"
                    ),
                    _fmt(c["tflops"], 2),
                    f"{c['memory_mb']:.0f} MB" if c["memory_mb"] is not None else "-",
                    _fmt(c["compile_s"], 1),
                    row["curve"],
                ]
            )
        head = ["row", "PC/BP FLOPs per update (XLA)", "TFLOP/s", "step memory"]
        head += ["compile s", "learning curve (each row's metric, per epoch)"]
        blocks.append(("table", head, cost))
    if contrasts:
        blocks.append(("h", 3, "Paired comparisons"))
        ctable = []
        contrasts = _fill_in_holm(contrasts)
        arms = [c.get("arm_a") or "" for c in contrasts] + list(rows)
        mixed = len({_family_of(a) for a in arms}) > 1
        for c in contrasts:
            a, b = _short(c.get("arm_a"), rows), _short(c.get("arm_b"), rows)
            if mixed:
                b += f" ({_family_of(c.get('arm_a') or '')})"
            # A handful of seeds and several contrasts: judge on the
            # Holm-adjusted p and say what the test says, not more.
            p, p_holm = c.get("p_value"), c.get("p_holm")
            sig = (
                None
                if not isinstance(p_holm, (int, float)) or p_holm != p_holm
                else p_holm < 0.05
            )
            words = {
                True: "yes (Holm-adjusted p < 0.05)",
                False: "no, could be seed noise",
            }
            g = c.get("hedges_gz")
            ci = _ci(c)
            ctable.append(
                [
                    f"{a} - {b}",
                    c.get("metric") or "-",
                    _sign(c.get("mean_diff")),
                    f"[{_sign(ci[0])}, {_sign(ci[1])}]" if ci else "-",
                    f"{p:.3g}" if isinstance(p, (int, float)) else "-",
                    _fmt_p(p_holm),
                    f"{g:+.2f}" if isinstance(g, (int, float)) and g == g else "-",
                    str(c.get("n", "-")),
                    words.get(sig, "-"),
                    _equivalence_cell(c),
                ]
            )
        head = ["difference (a - b)", "metric", "mean diff", "95% CI of diff"]
        head += ["p-value", "Holm p", "effect (Hedges g_z)", "pairs"]
        head += ["significant at 5%?", "equivalent at 5%? (TOST)"]
        blocks.append(("table", head, ctable))
        left_out = {}
        for c in contrasts:
            for row_id, seeds in (c.get("unpaired_seeds") or {}).items():
                if seeds:
                    left_out[row_id] = seeds
        if left_out:
            blocks.append(
                (
                    "p",
                    "Seeds left out of the paired comparisons, because not "
                    "every row finished them: "
                    + "; ".join(f"{r}: {s}" for r, s in sorted(left_out.items())),
                )
            )
    blocks += _provenance_blocks(rows)
    blocks += _notes_blocks(folder, root)
    all_notes = notes + [f"{r['id']}: {n}" for r in rows.values() for n in r["notes"]]
    if all_notes:
        blocks.append(("p", "Skipped or partial:"))
        blocks.append(("list", all_notes))
    return blocks


def _fill_in_holm(contrasts: list) -> list:
    """Holm-adjusted p for contrasts whose compare file has none.

    Each compare file is one family of tests, so the correction is worked
    out within its file, never across files, and a value a file already
    has is kept. A file holding a single pair gets none: one test alone
    is not a Holm correction.
    """
    by_file: dict = {}
    for c in contrasts:
        if "p_holm" not in c:
            by_file.setdefault(c.get("file") or "", []).append(c)
    filled = {}
    for group in by_file.values():
        if len(group) < 2:
            continue
        ps = [
            c["p_value"] if isinstance(c.get("p_value"), (int, float)) else math.nan
            for c in group
        ]
        for c, h in zip(group, holm(ps)):
            filled[id(c)] = h
    return [{**c, "p_holm": filled[id(c)]} if id(c) in filled else c for c in contrasts]


def _fmt_p(p):
    return f"{p:.3g}" if isinstance(p, (int, float)) and p == p else "-"


def _sign(x):
    return fmt_num(x, sign=True)


def _provenance_blocks(rows: dict) -> list:
    shas, hardware, dates = [], [], []
    for row in rows.values():
        m = row["manifest"]
        if m.get("git_sha"):
            shas.append(str(m["git_sha"])[:7])
        plat = m.get("platform") or {}
        where = ", ".join(m.get("devices") or []) or "?"
        if plat:
            where += f" ({plat.get('system', '?')} {plat.get('machine', '')})".rstrip()
        if m:
            hardware.append(where.replace(" )", ")"))
        if m.get("created_utc"):
            dates.append(str(m["created_utc"])[:10])
    if not (shas or hardware or dates):
        return [("p", "Provenance: no manifest.json found.")]

    def join(items):
        return ", ".join(dict.fromkeys(items)) or "?"

    text = f"Provenance: git `{join(shas)}` · hardware {join(hardware)} · run {join(dates)}"
    return [("p", text)]


def _notes_blocks(folder: Path, root: Path) -> list:
    blocks = []
    for path in sorted(folder.glob("*.md")):
        if path.name.upper().startswith("REPORT"):
            continue
        rel = path.relative_to(root).as_posix()
        try:
            lines = path.read_text().splitlines()
        except (OSError, UnicodeDecodeError):
            blocks.append(("p", f"Notes: [{rel}]({rel}) (could not read it)"))
            continue
        blocks.append(("p", f"Notes from [{rel}]({rel}):"))
        shown = lines[:NOTES_MAX_LINES]
        if len(lines) > NOTES_MAX_LINES:
            shown.append(f"... ({len(lines) - NOTES_MAX_LINES} more lines in the file)")
        blocks.append(("quote", shown))
    return blocks


def _depth_blocks(families, root) -> list:
    """One table of score against depth for rows swept over depth
    (fabricpc.bench.deep), across all their family folders. Each row is
    tagged with the results folder its family sits in, so the same row
    run in two places shows up twice instead of one silently winning."""
    try:
        from fabricpc.bench.deep import depth_table

        loaded = []
        for folder, dirs in families:
            try:
                source = str(Path(folder).parent.relative_to(root))
            except ValueError:  # the root is itself a family folder
                source = "."
            for d in dirs:
                loaded.append({**load_row(d), "source": source, "folder": folder})
        # Two family folders side by side can hold the same row; name those
        # by their own folder so neither replaces the other.
        seen = Counter((r["source"], r["id"]) for r in loaded)
        for r in loaded:
            if seen[(r["source"], r["id"])] > 1:
                try:
                    r["source"] = str(Path(r["folder"]).relative_to(root))
                except ValueError:
                    r["source"] = str(r["folder"])
        table = depth_table(loaded)
    except Exception as e:  # an extra view; never sink the page over it
        return [("p", f"Accuracy against depth: skipped ({e})")]
    if table is None:
        return []
    return [("h", 2, "Accuracy against depth"), ("table", *table)]


def build_report(root) -> list:
    """The whole page as a list of simple blocks, ready for ``render``."""
    root = Path(root)
    today = datetime.date.today().isoformat()
    blocks = [("h", 1, "FabricPC benchmark report")]
    blocks.append(("p", f"Results root: `{root}` · made {today}"))
    if not root.is_dir():
        return blocks + [("p", f"Results root not found: `{root}`")]
    blocks.append(
        (
            "p",
            "Each metric is the mean over seeds ± its standard error (SE). "
            "'vs backprop' is step time divided by the backprop row's step "
            "time. A comparison is paired seed by seed; 'significant' means "
            "p < 0.05.",
        )
    )
    families, others = [], []
    _scan(root, root, families, others)
    if not families:
        blocks.append(("p", "No benchmark results were found here."))
    for folder, row_dirs in families:
        try:
            blocks += _family_blocks(folder, row_dirs, root)
        except Exception as e:  # one odd folder must not sink the whole page
            blocks.append(("p", f"Skipped `{folder.name}`: could not read it ({e})"))
    blocks += _depth_blocks(families, root)
    if others:
        blocks.append(("h", 2, "Other files and folders (not benchmark results)"))
        blocks.append(("list", others))
    return blocks


# ---------------------------------------------------------------- rendering


def _md_cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def _render_md(blocks) -> str:
    out = []
    for block in blocks:
        kind = block[0]
        if kind == "h":
            out.append("#" * block[1] + " " + block[2])
        elif kind == "p":
            out.append(block[1])
        elif kind == "list":
            out.append("\n".join(f"- {item}" for item in block[1]))
        elif kind == "quote":
            out.append("\n".join(f"> {line}".rstrip() for line in block[1]))
        elif kind == "table":
            head, rows = block[1], block[2]
            lines = ["| " + " | ".join(head) + " |"]
            lines.append("|" + "|".join("---" for _ in head) + "|")
            lines += ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in rows]
            out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def _inline_html(text: str) -> str:
    text = html.escape(str(text))
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, text)


def _link(m) -> str:
    """A Markdown link as <a>, but only for http(s) or relative URLs, so a
    result file cannot slip in a ``javascript:`` link."""
    label, url = m.group(1), m.group(2)
    # Browsers ignore spaces, tabs and newlines inside a scheme ("java\tscript:").
    plain = re.sub(r"[\x00-\x20]", "", html.unescape(url))
    scheme = re.match(r"([A-Za-z][A-Za-z0-9+.-]*):", plain)
    if scheme and scheme.group(1).lower() not in ("http", "https"):
        return label
    return f'<a href="{url}">{label}</a>'


_CSS = (
    "body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;"
    "padding:0 16px;line-height:1.45}table{border-collapse:collapse;margin:1em 0}"
    "td,th{border:1px solid #bbb;padding:4px 8px;text-align:left}"
    "th{background:#eee}blockquote{border-left:3px solid #bbb;margin:1em 0;"
    "padding:0 1em;color:#444;white-space:pre-wrap}"
)


def _render_html(blocks) -> str:
    out = []
    for block in blocks:
        kind = block[0]
        if kind == "h":
            out.append(f"<h{block[1]}>{_inline_html(block[2])}</h{block[1]}>")
        elif kind == "p":
            out.append(f"<p>{_inline_html(block[1])}</p>")
        elif kind == "list":
            items = "".join(f"<li>{_inline_html(i)}</li>" for i in block[1])
            out.append(f"<ul>{items}</ul>")
        elif kind == "quote":
            text = "\n".join(html.escape(line) for line in block[1])
            out.append(f"<blockquote>{text}</blockquote>")
        elif kind == "table":
            head = "".join(f"<th>{html.escape(h)}</th>" for h in block[1])
            body = "".join(
                "<tr>" + "".join(f"<td>{_inline_html(c)}</td>" for c in r) + "</tr>"
                for r in block[2]
            )
            out.append(f"<table><tr>{head}</tr>{body}</table>")
    return (
        '<!doctype html>\n<html><head><meta charset="utf-8">'
        "<title>FabricPC benchmark report</title>"
        f"<style>{_CSS}</style></head><body>\n" + "\n".join(out) + "\n</body></html>\n"
    )


def render(blocks, fmt: str = "md") -> str:
    return _render_html(blocks) if fmt == "html" else _render_md(blocks)


def run_report(root, out=None, fmt=None) -> str:
    """Build the page and write it to ``out`` (or just return it)."""
    if fmt is None:
        fmt = "html" if out and str(out).endswith((".html", ".htm")) else "md"
    text = render(build_report(root), fmt)
    if out:
        Path(out).write_text(text)
    return text
