from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path


class LockBusyError(RuntimeError):
    pass


@contextmanager
def file_lock(lock_path: str):
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode("utf-8"))
        yield
    except FileExistsError as exc:
        raise LockBusyError(f"lock already exists: {lock_path}") from exc
    finally:
        if fd is not None:
            os.close(fd)
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass

