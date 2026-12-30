"""Several callers that download to the same destination at the same time."""

import errno
import hashlib
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import audiokit
from audiokit import AudiokitError, download_file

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
