"""One run at a time per row folder.

Two runs writing the same ``<out>/<row>`` (a queue restarted while the old
one is still alive, the same command in two terminals) clear and rewrite
each other's trial files, and the summary that comes out describes neither.
A run takes ``<out>/<row>/.lock`` for as long as it writes there.
"""

import contextlib
import json
import os
import socket
import sys
import time
from pathlib import Path

LOCK_FILE = ".lock"


class LockHeld(RuntimeError):
    """Another live process is writing this row folder."""


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError, TypeError, OverflowError):
        return False
    except PermissionError:  # it exists, under another user
        return True
    return True


def _take(path: Path) -> None:
    me = {"pid": os.getpid(), "host": socket.gethostname(), "since": time.time()}
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as f:
        json.dump(me, f)


@contextlib.contextmanager
def row_lock(out_dir, row_id: str):
    """Hold the row folder's lock, or raise LockHeld if a live run has it.

    A lock whose process is gone (a killed run, a session that ended) is
    taken over with a line on stderr. A lock from another machine cannot be
    checked, so it is taken over too: results folders are copied between
    machines far more often than two machines share one live.
    """
    folder = Path(out_dir) / row_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / LOCK_FILE
    try:
        _take(path)
    except FileExistsError:
        try:
            other = json.loads(path.read_text())
        except (OSError, ValueError):
            other = {}
        here = other.get("host") == socket.gethostname()
        if here and _alive(other.get("pid")):
            raise LockHeld(
                f"another run (process {other.get('pid')}) is writing {folder}; "
                "wait for it, stop it, or use another --out"
            ) from None
        print(
            f"{folder}: taking over a lock left behind by process "
            f"{other.get('pid')} on {other.get('host')}",
            file=sys.stderr,
        )
        path.unlink(missing_ok=True)
        _take(path)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)
