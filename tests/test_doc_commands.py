"""Every benchmark command the docs show must be one the command line takes.

``test_doc_snippets`` checks the Python blocks of the docs. The shell
commands were never checked, so a guide could tell the reader to type a
flag that does not exist or a plan file that moved (the 2026-10-11 audit
found exactly that). This reads every ``python -m fabricpc.bench ...`` in
the user guides and the README, in code blocks and in inline code, and
checks it against the real parsers without running anything.
"""

import re
import shlex
from pathlib import Path

import pytest

from fabricpc.bench import __main__ as bench_main
from fabricpc.bench import queue
from fabricpc.bench.registry import COMPARISONS, ROWS

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = sorted((REPO_ROOT / "docs" / "user_guides").glob("*.md"))
DOC_FILES.append(REPO_ROOT / "README.md")
PREFIX = "python -m fabricpc.bench"

# First words that are commands, not rows. Kept honest by
# test_the_parser_help_names_every_command.
COMMANDS = {
    "list",
    "compare",
    "smoke",
    "regress",
    "validate",
    "refresh",
    "probe",
    "queue",
    "report",
    "doctor",
    "trend",
    "cycles",
    "tune",
}
# Rows the "adding a model" section of guide 18 has the reader define.
EXAMPLE_ROWS = {"mnist-wide-mlp", "mnist-wide-mlp-spc"}


def _commands_in(text: str):
    """(line number, command text) for every benchmark command in ``text``.

    Joins lines ending in a backslash, reads inline code as well as code
    blocks, and cuts the command at the first shell operator or comment.
    """
    found = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line, start = lines[i], i + 1
        while line.rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
            line = line.rstrip()[:-1].rstrip() + " " + lines[i].strip()
        i += 1
        if PREFIX not in line:
            continue
        # Inline code keeps one command per pair of backticks; a line of a
        # code block is one command.
        pieces = re.findall(r"`([^`]*)`", line) if "`" in line else [line]
        for piece in pieces:
            at = piece.find(PREFIX)
            if at < 0:
                continue
            command = re.split(r"\s+#|\s*\|\s|&&|;|\s\d?>", piece[at:])[0].strip()
            found.append((start, command))
    return found


def _is_synopsis(command: str) -> bool:
    """A usage line (``queue <plan.json> [--dry-run]``), not a real command."""
    return bool(re.search(r"\[|\]|\|", command)) or "<" in command


def _check(command: str):
    """Why this documented command would be refused, or None if it is fine."""
    try:
        words = shlex.split(command)[3:]
    except ValueError as e:
        return f"cannot be split into words ({e})"
    if not words:
        return "names no command or row"
    try:
        if words[0] == "queue":
            args = queue._parser().parse_args(words[1:])
            plan_path = Path(args.plan)
            if plan_path.parts[:1] == ("fabricpc",):
                if not (REPO_ROOT / plan_path).is_file():
                    return f"the plan {plan_path} is not in the repository"
                plan = queue.load_plan(REPO_ROOT / plan_path)
                ids = {job.id for job in plan.jobs}
                missing = [i for i in queue._split_only(args.only) if i not in ids]
                if missing:
                    return f"--only names jobs not in the plan: {missing}"
            return None
        args = bench_main._parser().parse_args(words)
    except SystemExit:
        return "the parser refuses it (unknown flag or bad value)"
    problems = bench_main._check_numbers(args)
    if problems:
        return "; ".join(problems)
    known = set(ROWS) | set(COMPARISONS) | EXAMPLE_ROWS
    if args.target not in COMMANDS:
        if args.target not in known:
            return f"{args.target!r} is not a command, a row or a family"
    elif args.target in ("probe", "tune", "compare"):
        unknown = [r for r in args.rows if r not in known]
        if unknown or not args.rows:
            return f"{args.target} needs rows or a family we have, got {args.rows}"
    return None


def _documented():
    out = []
    for path in DOC_FILES:
        for line, command in _commands_in(path.read_text()):
            if not _is_synopsis(command):
                out.append((f"{path.relative_to(REPO_ROOT)}:{line}", command))
    return out


DOCUMENTED = _documented()


def test_the_docs_show_benchmark_commands_at_all():
    # Guards the collector: if it found nothing, every check below would pass.
    assert len(DOCUMENTED) >= 30
    assert any(" queue " in c for _, c in DOCUMENTED)
    assert any("--expect-gpu" in c for _, c in DOCUMENTED)


@pytest.mark.parametrize("where, command", DOCUMENTED, ids=[w for w, _ in DOCUMENTED])
def test_a_documented_command_is_one_the_command_line_takes(where, command):
    problem = _check(command)
    assert problem is None, f"{where}: `{command}`: {problem}"


def test_the_parser_help_names_every_command():
    help_text = bench_main._parser().format_help()
    for name in COMMANDS:
        assert f"'{name}'" in help_text, name


# --- the checker itself ---------------------------------------------------


def test_a_command_split_over_lines_is_read_as_one():
    text = "```bash\npython -m fabricpc.bench queue plan.json \\\n    --out runs\n```\n"
    assert _commands_in(text) == [
        (2, "python -m fabricpc.bench queue plan.json --out runs")
    ]


def test_comments_pipes_and_redirects_end_a_command():
    text = (
        "python -m fabricpc.bench smoke   # the short run\n"
        "python -m fabricpc.bench queue p.json --out r 2>&1 | tee log\n"
        "run `python -m fabricpc.bench list` and then `python -m fabricpc.bench smoke`\n"
    )
    assert [c for _, c in _commands_in(text)] == [
        "python -m fabricpc.bench smoke",
        "python -m fabricpc.bench queue p.json --out r",
        "python -m fabricpc.bench list",
        "python -m fabricpc.bench smoke",
    ]


@pytest.mark.parametrize(
    "command, word",
    [
        ("python -m fabricpc.bench mnist-mlp-spc --no-such-flag", "refuses"),
        ("python -m fabricpc.bench mnist-mpl-spc", "not a command"),
        ("python -m fabricpc.bench mnist-mlp --trials 0", "--trials"),
        (
            "python -m fabricpc.bench queue plans/gpu_campaign.json --frobnicate",
            "refuses",
        ),
        (
            "python -m fabricpc.bench queue fabricpc/bench/plans/nope.json --out r",
            "not in the repository",
        ),
        (
            "python -m fabricpc.bench queue fabricpc/bench/plans/final_round.json "
            "--out r --only mnist-fcresnet999",
            "not in the plan",
        ),
        ("python -m fabricpc.bench tune mnist-mpl", "needs rows"),
    ],
)
def test_the_checker_catches_a_wrong_command(command, word):
    assert word in _check(command)


def test_a_usage_line_is_not_checked_as_a_command():
    assert _is_synopsis(
        "python -m fabricpc.bench queue <plan.json> --out <dir> [--dry-run]"
    )
    assert not _is_synopsis("python -m fabricpc.bench mnist-mlp --trials 5")


# --- --seeds ----------------------------------------------------------------


def test_seeds_is_another_name_for_trials():
    # The sponsor's spec (issue #59) writes `--seeds 5`.
    assert bench_main._parser().parse_args(["mnist-mlp", "--seeds", "5"]).trials == 5
    assert bench_main._parser().parse_args(["mnist-mlp", "--trials", "5"]).trials == 5


def test_a_bad_seeds_value_is_refused_like_a_bad_trials_value(capsys):
    with pytest.raises(SystemExit):
        bench_main.main(["mnist-mlp-spc", "--seeds", "0"])
    assert "nothing was run" in capsys.readouterr().err
