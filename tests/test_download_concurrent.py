"""Several callers that download to the same destination at the same time."""

import errno
import hashlib
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import audiokit
from audiokit import AudiokitError, _lock, download_file

WAIT = 10  # seconds until a test gives up
OLD, A, B = b"old model", b"AAAAbbbb", b"CCCCdddd"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


class _Call(threading.Thread):
    """``download_file`` in a thread."""

    def __init__(self, *args, **kwargs):
        super().__init__(daemon=True)
        self.args, self.kwargs, self.error = args, kwargs, None
        self.start()

    def run(self):
        try:
            download_file(*self.args, progress=False, **self.kwargs)
        except AudiokitError as exc:
            self.error = exc

    def finish(self):
        self.join(WAIT)
        assert not self.is_alive()
        return self.error


class _Gate:
    """A point where one caller waits until the test lets it go on."""

    def __init__(self):
        self.reached, self.opened = threading.Event(), threading.Event()

    def __call__(self):
        self.reached.set()
        assert self.opened.wait(WAIT)

    def wait_until_reached(self):
        assert self.reached.wait(WAIT)


@pytest.fixture
def gate():
    gate = _Gate()
    yield gate
    gate.opened.set()  # let the server thread end if the test failed


def _first_stops_midway(gate, first, others):
    """The first response announces *first* and waits at *gate*, then sends only half of it."""
    def respond(handler):
        if len(handler.server.requests) > 1:
            return handler.reply(200, others, {"Content-Length": len(others)})
        handler.reply(200, b"", {"Content-Length": len(first)})
        gate()
        handler.wfile.write(first[:len(first) // 2])
    return respond


def _start_process(url, dest, sha256):
    """``download_file`` in a new process, which has printed a line before it starts."""
    code = (
        "import sys; from audiokit import download_file; print('ready', flush=True); "
        "download_file(sys.argv[1], sys.argv[2], sha256=sys.argv[3], progress=False)"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(audiokit.__file__).parents[1])}
    process = subprocess.Popen(
        [sys.executable, "-c", code, url, str(dest), sha256],
        env=env, stdout=subprocess.PIPE, text=True,
    )
    assert process.stdout.readline() == "ready\n"
    return process


def test_failing_caller_does_not_change_the_file_of_another(server, gate, tmp_path):
    dest = tmp_path / "model.onnx"
    server.respond = _first_stops_midway(gate, A, B)
    first = _Call(server.url, dest, sha256=_sha256(A))
    gate.wait_until_reached()
    second = _Call(server.url, dest, sha256=_sha256(B))
    second.join(0.3)
    assert len(server.requests) == 1  # the second caller waits for the first
    gate.opened.set()

    assert "received 4 of 8 bytes" in str(first.finish())
    assert second.finish() is None
    assert dest.read_bytes() == B
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_no_other_caller_can_replace_the_bytes_after_verification(server, gate, monkeypatch, tmp_path):
    dest = tmp_path / "model.onnx"
    published = []

    def replace(src, dst, _replace=os.replace):
        if not published:
            gate()
        published.append(Path(src).read_bytes())
        _replace(src, dst)

    monkeypatch.setattr("audiokit.download.os.replace", replace)
    server.respond = lambda handler: handler.reply(
        200, [A, B][len(server.requests) - 1], {"Content-Length": 8})

    first = _Call(server.url, dest, sha256=_sha256(A))
    gate.wait_until_reached()
    second = _Call(server.url, dest, sha256=_sha256(B))
    second.join(0.3)
    assert (tmp_path / "model.onnx.part").read_bytes() == A
    gate.opened.set()

    assert (first.finish(), second.finish()) == (None, None)
    assert published == [A, B]
    assert dest.read_bytes() == B


def test_waiting_caller_uses_the_file_that_the_first_one_verified(server, gate, tmp_path):
    dest = tmp_path / "model.onnx"

    def respond(handler):
        gate()
        handler.reply(200, A, {"Content-Length": 8})

    server.respond = respond
    calls = [_Call(server.url, dest, sha256=_sha256(A)) for _ in range(8)]
    gate.wait_until_reached()
    gate.opened.set()
    assert [call.finish() for call in calls] == [None] * 8
    assert len(server.requests) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_caller_that_waited_keeps_the_next_one_out(server, gate, tmp_path):
    dest = tmp_path / "model.onnx"
    second_gate = _Gate()

    def respond(handler):
        [gate, second_gate, lambda: None][len(server.requests) - 1]()
        handler.reply(200, A, {"Content-Length": 8})

    server.respond = respond
    try:
        first = _Call(server.url, dest)
        gate.wait_until_reached()
        second = _Call(server.url, dest)
        second.join(0.3)  # it waits for the lock file that the first caller removes
        gate.opened.set()
        second_gate.wait_until_reached()
        third = _Call(server.url, dest)
        third.join(0.3)
        assert len(server.requests) == 2
    finally:
        second_gate.opened.set()
    assert [call.finish() for call in (first, second, third)] == [None] * 3


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_forked_child_does_not_keep_the_lock(server, gate, monkeypatch, tmp_path):
    dest = tmp_path / "model.onnx"
    lock_file_is_open = threading.Semaphore(0)

    def acquire(fd, _acquire=_lock._acquire):
        lock_file_is_open.release()
        return _acquire(fd)

    def respond(handler):
        gate()
        handler.reply(200, A, {"Content-Length": 8})

    monkeypatch.setattr(_lock, "_acquire", acquire)
    server.respond = respond
    calls = [_Call(server.url, dest) for _ in range(3)]
    gate.wait_until_reached()
    for _ in calls:
        assert lock_file_is_open.acquire(timeout=WAIT)
    child = os.fork()  # inherits the open lock file of all three
    if child == 0:
        signal.pause()
        os._exit(0)
    try:
        gate.opened.set()
        assert [call.finish() for call in calls] == [None] * 3
    finally:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)


def test_waiting_caller_lets_other_greenlets_run(monkeypatch, tmp_path):
    """With gevent, the caller that has the lock can only go on during ``time.sleep``."""
    holder = _lock.file_lock(tmp_path / "lock")
    assert holder.__enter__()
    monkeypatch.setattr("audiokit._lock.time.sleep", lambda _: holder.__exit__(None, None, None))
    result = []

    def wait():
        with _lock.file_lock(tmp_path / "lock") as locked:
            result.append(locked)

    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    thread.join(WAIT)
    assert result == [True]


def test_processes_wait_for_each_other(server, gate, tmp_path):
    dest = tmp_path / "model.onnx"

    def respond(handler):
        gate()
        handler.reply(200, A, {"Content-Length": 8})

    server.respond = respond
    with _start_process(server.url, dest, _sha256(A)) as first:
        gate.wait_until_reached()
        with _start_process(server.url, dest, _sha256(A)) as second:
            with pytest.raises(subprocess.TimeoutExpired):
                second.wait(0.5)
            assert len(server.requests) == 1
            gate.opened.set()
            assert (first.wait(WAIT), second.wait(WAIT)) == (0, 0)
    assert len(server.requests) == 1
    assert dest.read_bytes() == A


def test_killed_process_does_not_block_the_next_caller(server, gate, tmp_path):
    dest = tmp_path / "model.onnx"
    server.respond = _first_stops_midway(gate, A, B)
    with _start_process(server.url, dest, _sha256(A)) as process:
        gate.wait_until_reached()
        process.kill()
    call = _Call(server.url, dest, sha256=_sha256(B))
    assert call.finish() is None
    assert dest.read_bytes() == B
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_failed_replacement_keeps_the_existing_file_and_releases_the_lock(server, monkeypatch, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(OLD)
    server.respond = lambda handler: handler.reply(200, A, {"Content-Length": 8})

    def replace(src, dst):
        raise PermissionError(errno.EACCES, "file is in use")

    with monkeypatch.context() as patch:
        patch.setattr("audiokit.download.os.replace", replace)
        with pytest.raises(AudiokitError, match="file is in use"):
            download_file(server.url, dest, progress=False)
    assert dest.read_bytes() == OLD

    assert _Call(server.url, dest).finish() is None
    assert dest.read_bytes() == A
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_lock_file_of_another_user(server, monkeypatch, tmp_path):
    dest = tmp_path / "model.onnx"
    lock_file = tmp_path / ".model.onnx.lock"
    lock_file.touch()

    def open_(path, *args, _open=os.open, **kwargs):
        if path == lock_file:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return _open(path, *args, **kwargs)

    monkeypatch.setattr("audiokit._lock.os.open", open_)
    server.respond = lambda handler: handler.reply(200, A, {"Content-Length": 8})
    download_file(server.url, dest, progress=False)
    assert dest.read_bytes() == A
    assert sorted(p.name for p in tmp_path.iterdir()) == [".model.onnx.lock", "model.onnx"]


def test_file_system_without_locks(server, gate, monkeypatch, tmp_path):
    def flock(fd, operation):
        raise OSError(errno.ENOSYS, "Function not implemented")

    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr(fcntl, "flock", flock)
    dest = tmp_path / "model.onnx"
    server.respond = _first_stops_midway(gate, A, B)
    first = _Call(server.url, dest, sha256=_sha256(A))
    gate.wait_until_reached()
    second = _Call(server.url, dest, sha256=_sha256(B))
    assert second.finish() is None  # it does not wait, but uses a partial file of its own
    gate.opened.set()
    assert "received 4 of 8 bytes" in str(first.finish())
    assert dest.read_bytes() == B
    assert not list(tmp_path.glob("*.part"))
