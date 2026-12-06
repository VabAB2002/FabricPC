"""One writer per results folder, and no mixing of rehearsals with real runs."""

import json
import os

import pytest

from fabricpc.bench import queue, refresh
from fabricpc.bench.__main__ import main
from fabricpc.bench.lock import LockHeld, row_lock
from fabricpc.bench.registry import COMPARISONS
from tests.test_bench_queue import FakeRun, read_status, write_plan

ROW = "mnist-mlp-spc"


def _dead_pid():
    pid = 2**22 - 7  # above the usual pid range on macOS and Linux
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return pid
    except PermissionError:
        pass
    pytest.skip("could not find a pid that is not running")


# --- the lock ---------------------------------------------------------------


def test_a_row_folder_is_locked_while_a_run_writes_to_it(tmp_path):
    with row_lock(tmp_path, ROW):
        lock = tmp_path / ROW / ".lock"
        assert json.loads(lock.read_text())["pid"] == os.getpid()
        with pytest.raises(LockHeld) as held:
            with row_lock(tmp_path, ROW):
                pass
        assert str(os.getpid()) in str(held.value)
    assert not lock.exists()


def test_the_lock_is_released_when_the_run_raises(tmp_path):
    with pytest.raises(RuntimeError):
        with row_lock(tmp_path, ROW):
            raise RuntimeError("boom")
    assert not (tmp_path / ROW / ".lock").exists()


def test_a_lock_left_by_a_process_that_is_gone_is_taken_over(tmp_path, capsys):
    import socket

    folder = tmp_path / ROW
    folder.mkdir()
    (folder / ".lock").write_text(
        json.dumps({"pid": _dead_pid(), "host": socket.gethostname()})
    )
    with row_lock(tmp_path, ROW):
        assert json.loads((folder / ".lock").read_text())["pid"] == os.getpid()
    assert "left behind" in capsys.readouterr().err


def test_another_rows_lock_does_not_block_this_row(tmp_path):
    with row_lock(tmp_path, "mnist-mlp-epc"):
        with row_lock(tmp_path, ROW):
            pass


def test_a_run_refuses_a_folder_another_run_is_writing(tmp_path, capsys):
    with row_lock(tmp_path, ROW):
        code = main([ROW, "--out", str(tmp_path), "--trials", "2"])
    assert code == 2
    assert "another run" in capsys.readouterr().err
    assert not list((tmp_path / ROW).glob("trial*.json"))


# --- rehearsals stay out of real results -------------------------------------


def test_a_rehearsal_refuses_a_folder_of_real_results(tmp_path, capsys):
    out = tmp_path / "campaign"
    path = write_plan(tmp_path, [{"id": "mnist-mlp"}])
    assert queue.cli([str(path), "--out", str(out)], run_main=FakeRun(out)) == 0
    assert read_status(out)["rehearsal"] is False
    fake = FakeRun(out)
    assert queue.cli([str(path), "--rehearse", "--out", str(out)], run_main=fake) == 2
    assert fake.calls == []
    assert "rehears" in capsys.readouterr().err


def test_a_real_run_refuses_a_rehearsal_folder(tmp_path, capsys):
    out = tmp_path / "rehearsal"
    path = write_plan(tmp_path, [{"id": "mnist-mlp"}])
    fake = FakeRun(out)
    assert queue.cli([str(path), "--rehearse", "--out", str(out)], run_main=fake) == 0
    assert read_status(out)["rehearsal"] is True
    fake = FakeRun(out)
    assert queue.cli([str(path), "--out", str(out)], run_main=fake) == 2
    assert fake.calls == []
    assert "rehears" in capsys.readouterr().err


def test_a_rehearsal_can_be_run_again_into_its_own_folder(tmp_path):
    out = tmp_path / "rehearsal"
    path = write_plan(tmp_path, [{"id": "mnist-mlp"}])
    for _ in range(2):
        fake = FakeRun(out)
        assert (
            queue.cli([str(path), "--rehearse", "--out", str(out)], run_main=fake) == 0
        )


# --- refresh keeps a comparison's own margin -----------------------------------


@pytest.mark.parametrize(
    "saved, wanted",
    [
        ({"equivalence_margin": 0.02}, 0.02),
        ({"equivalence_margin": None}, 0),
        ({}, None),
    ],
)
def test_refresh_rebuilds_a_comparison_with_the_margin_it_had(
    tmp_path, monkeypatch, saved, wanted
):
    family = COMPARISONS["mnist-mlp"]
    seen = {}

    def fake_compare(out_root, fam, *, metric, margin=None):
        seen.update(metric=metric, margin=margin)

    monkeypatch.setattr(refresh, "compare_family", fake_compare)
    path = tmp_path / "compare-mnist-mlp.json"
    path.write_text(
        json.dumps({"comparison": family.id, "metric": "accuracy", **saved})
    )
    assert refresh._rebuild_compare(path, tmp_path, set(family.rows)) is True
    assert seen == {"metric": "accuracy", "margin": wanted}
