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

    Waits until the lock is free. If the process is killed, the system releases the
    lock as soon as the children that it forked in the meantime have ended too.

    Yields ``False`` without a lock, and leaves the file, if the file belongs to
    another user or the file system does not support locks.
    """
    while True:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        except PermissionError:
            fd = None
            break
        try:
            locked = _acquire(fd)
            # The caller before us may have removed the file while we waited for it.
            if not locked or _is_open_file(fd, path):
                break
        except BaseException:
            _close(fd)
            raise
        _close(fd)

    if fd is None:
        yield False
        return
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

    def _close(fd: int) -> None:
        with contextlib.suppress(OSError):  # it was not locked
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        os.close(fd)

    def _release(fd: int, path: Path, locked: bool) -> None:
        _close(fd)
        with contextlib.suppress(OSError):  # another caller waits for it
            os.unlink(path)

else:

    def _acquire(fd: int) -> bool:
        while True:
            try:
                # Waiting in flock() would also stop the caller that has the lock if
                # both are gevent greenlets in the same thread.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:  # another caller has it
                time.sleep(0.1)
            except OSError:
                return False

    def _is_open_file(fd: int, path: Path) -> bool:
        try:
            return os.path.samestat(os.fstat(fd), os.stat(path))
        except FileNotFoundError:
            return False

    def _close(fd: int) -> None:
        # Closing alone does not release the lock if a forked child has the file open too.
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    def _release(fd: int, path: Path, locked: bool) -> None:
        try:
            # Only the holder may remove the file, and only before it lets go:
            # afterwards the file may belong to the next caller.
            if locked and _is_open_file(fd, path):
                with contextlib.suppress(OSError):
                    os.unlink(path)
        finally:
            _close(fd)
