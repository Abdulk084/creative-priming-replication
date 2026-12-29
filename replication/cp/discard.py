"""The discard list: prompt ids that must never be trained on (owner rule R4).

The file is data/prepared/discard_ids.json by default, in the form

    {"note": "why these ids are here", "ids": ["id1", "id2", ...]}

It starts with the prompts found by hand and grows during training: when the primer grader refuses a
prompt, train_cp.py appends that prompt's id here, so the prompt is skipped after any restart and in
later epochs. scripts/prep_data.py and the eval scripts read the same file through this module.

Writes are atomic: the new content goes to a temporary file in the same folder, is flushed to disk, and
then replaces the old file with os.replace (one rename). A crash or power cut leaves either the old file
or the new one, never half a file. A lock file (fcntl.flock) stops two processes from losing each
other's appends.
"""

import fcntl
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISCARD_FILE = ROOT / "data" / "prepared" / "discard_ids.json"
DEFAULT_NOTE = "Prompt ids that must never be used for training."


def _read(path):
    path = Path(path)
    if not path.exists():
        return {"note": DEFAULT_NOTE, "ids": []}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):  # tolerate a bare list
        data = {"note": DEFAULT_NOTE, "ids": data}
    if not isinstance(data.get("ids"), list):
        raise ValueError(f"{path}: expected {{'note': ..., 'ids': [...]}}")
    return data


def load_discard_ids(path=DISCARD_FILE):
    """The set of discarded prompt ids (empty if the file does not exist). path=None also gives an empty set."""
    if path is None:
        return set()
    return {str(i) for i in _read(path)["ids"]}


@contextmanager
def _locked(path):
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _full_fsync(fd):
    """fsync that also empties the drive's write cache on macOS (fcntl F_FULLFSYNC; plain os.fsync does not).
    # GAP: G20k (R4, review fix): an appended discard id must survive a power cut."""
    if sys.platform == "darwin":
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass
    os.fsync(fd)


full_fsync = _full_fsync  # public name, also used by cp.clients.DiskCache(durable=True) and cp.minors_check


def _atomic_write_json(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            _full_fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    # Make the rename itself durable.
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        _full_fsync(dir_fd)
    finally:
        os.close(dir_fd)


def append_discard_ids(path, ids, note=None):
    """Add ids to the discard file (keeps the existing order, skips ids already there).

    Returns the list of ids that were new. The "note" field is kept as it is; a non-empty `note`
    replaces it only when the file is created here.
    """
    if path is None:
        return []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path):
        existed = path.exists()
        data = _read(path)
        if not existed and note:
            data["note"] = note
        have = {str(i) for i in data["ids"]}
        new = []
        for i in ids:
            i = str(i)
            if i not in have:
                have.add(i)
                new.append(i)
        if new:
            data["ids"] = list(data["ids"]) + new
            _atomic_write_json(path, data)
    return new
