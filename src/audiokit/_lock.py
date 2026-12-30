"""A lock file that callers in any thread or process can wait for."""

import contextlib
import os
import time
from pathlib import Path
from typing import Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[bool]:
    """Hold an exclusive lock on the file *path*, and remove the file afterwards.

    Waits until the lock is free. The system releases it when a process dies.
    Yields ``False`` without a lock if the file system does not support them.
    """
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            locked = _acquire(fd)
            # The caller before us may have removed the file while we waited for it.
            if not locked or _is_open_file(fd, path):
                break
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)

    try:
        yield locked
    finally:
        _release(fd, path, locked)


if os.name == "nt":

    def _acquire(fd: int) -> bool:
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return True
            except PermissionError:  # another caller has it
                time.sleep(0.1)
            except OSError:
                return False

    def _is_open_file(fd: int, path: Path) -> bool:
        return True  # Windows does not remove a file that is open

    def _release(fd: int, path: Path, locked: bool) -> None:
        if locked:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        os.close(fd)
        with contextlib.suppress(OSError):  # another caller waits for it
            os.unlink(path)

else:

    def _acquire(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return True
        except OSError:
            return False

    def _is_open_file(fd: int, path: Path) -> bool:
        try:
            return os.path.samestat(os.fstat(fd), os.stat(path))
        except FileNotFoundError:
            return False

    def _release(fd: int, path: Path, locked: bool) -> None:
        try:
            # Only the holder may remove the file, and only before it lets go:
            # afterwards the file may belong to the next caller.
            if locked and _is_open_file(fd, path):
                with contextlib.suppress(OSError):
                    os.unlink(path)
        finally:
            if locked:  # closing is not enough if a forked child has the file open too
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
