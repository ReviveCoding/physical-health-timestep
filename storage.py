"""Atomically publish complete JSON and binary files."""

import json
import os
import tempfile
from pathlib import Path


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, value):
    data = (
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    atomic_write(path, lambda stream: stream.write(data))
