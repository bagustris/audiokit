import functools
import hashlib
import http.server
import re
import socket
import tarfile
import threading

import pytest

from audiokit import download_file, safe_tar_members
from audiokit.errors import AudiokitError


@pytest.fixture
def http_server(tmp_path):
    """Serve ``tmp_path`` over HTTP on an ephemeral port. Yields (base_url, dir)."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}", tmp_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_download_fresh(http_server, tmp_path):
    base_url, served_dir = http_server
    payload = b"hello audiokit" * 1000
    (served_dir / "blob.bin").write_bytes(payload)

    dest = tmp_path / "out" / "blob.bin"  # nested -> exercises parent mkdir
    download_file(f"{base_url}/blob.bin", dest, progress=False)

    assert dest.read_bytes() == payload


def test_download_restart_when_server_ignores_range(http_server, tmp_path):
    base_url, served_dir = http_server
    payload = b"0123456789" * 500
    (served_dir / "blob.bin").write_bytes(payload)

    # NOTE: dest must live outside the served directory, otherwise it *is* the
    # file the server returns and the test would download its own partial bytes.
    dest = tmp_path / "dl" / "blob.bin"
    dest.parent.mkdir()
    dest.write_bytes(b"partial")  # pre-existing partial triggers a Range request

    # SimpleHTTPRequestHandler ignores Range (returns 200) -> code restarts cleanly.
    download_file(f"{base_url}/blob.bin", dest, progress=False)

    assert dest.read_bytes() == payload


def test_download_file_url_restarts_partial_destination(tmp_path):
    payload = b"file-url payload" * 100
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    dest = tmp_path / "dest.bin"
    dest.write_bytes(b"partial")

    download_file(source.as_uri(), dest, progress=False)

    assert dest.read_bytes() == payload


def test_download_bad_url_raises():
    with pytest.raises(AudiokitError):
        download_file("http://127.0.0.1:1/nope.bin", "/tmp/audiokit_should_not_exist.bin",
                      progress=False)


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves ``server.payload`` with ``Range`` support, at most ``server.limit`` bytes at a time."""

    def do_GET(self):
        self.server.ranges.append(self.headers.get("Range"))
        data, size = self.server.payload, len(self.server.payload)
        start = int(re.search(r"\d+", self.headers.get("Range", "0"))[0])
        if start and start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
        self.send_header("Content-Length", str(size - start))
        self.end_headers()
        self.wfile.write(data[start:start + self.server.limit])  # then the connection closes

    def log_message(self, *args):
        pass


@pytest.fixture
def range_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    server.payload, server.limit, server.ranges = bytes(range(256)) * 800, 10**9, []
    server.url = f"http://127.0.0.1:{server.server_address[1]}/model.onnx"
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_download_that_ends_early_is_an_error_and_can_be_resumed(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    range_server.limit = 100_000
    with pytest.raises(AudiokitError, match="received 100000 of 204800 bytes"):
        download_file(range_server.url, dest, progress=False)
    assert not dest.exists()

    range_server.limit = 10**9
    download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == range_server.payload
    assert range_server.ranges == [None, "bytes=100000-"]
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_download_failure_keeps_the_existing_file(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"old model")
    range_server.limit = 10
    with pytest.raises(AudiokitError, match="incomplete"):
        download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == b"old model"


def test_complete_file_is_not_downloaded_again(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(range_server.payload)
    download_file(range_server.url, dest, progress=False)
    assert range_server.ranges == ["bytes=204800-"]          # answered with 416
    assert dest.read_bytes() == range_server.payload


def test_partial_file_of_an_earlier_version_at_dest_is_replaced(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(range_server.payload[:1000])
    download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == range_server.payload


def test_complete_partial_file_is_only_moved(range_server, tmp_path):
    part = tmp_path / "model.onnx.part"                      # stopped before the rename
    part.write_bytes(range_server.payload)
    download_file(range_server.url, tmp_path / "model.onnx", progress=False)
    assert range_server.ranges == ["bytes=204800-"]
    assert (tmp_path / "model.onnx").read_bytes() == range_server.payload
    assert not part.exists()


def test_partial_file_longer_than_the_new_one_is_restarted(range_server, tmp_path):
    (tmp_path / "model.onnx.part").write_bytes(b"x" * 300_000)
    download_file(range_server.url, tmp_path / "model.onnx", progress=False)
    assert (tmp_path / "model.onnx").read_bytes() == range_server.payload


def test_resumed_file_with_wrong_hash_can_be_downloaded_again(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    sha256 = hashlib.sha256(range_server.payload).hexdigest()
    (tmp_path / "model.onnx.part").write_bytes(b"other version")
    with pytest.raises(AudiokitError, match="SHA-256 mismatch for .*model.onnx: "):
        download_file(range_server.url, dest, sha256=sha256, progress=False)
    assert not list(tmp_path.iterdir())
    download_file(range_server.url, dest, sha256=sha256, progress=False)
    assert dest.read_bytes() == range_server.payload


def test_stalled_connection_times_out(monkeypatch, tmp_path):
    monkeypatch.setattr("audiokit.download._TIMEOUT", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as server:   # never answers
        url = f"http://127.0.0.1:{server.getsockname()[1]}/model.onnx"
        with pytest.raises(AudiokitError, match="timed out"):
            download_file(url, tmp_path / "model.onnx", progress=False)


def test_safe_tar_members_filters_traversal(tmp_path):
    tar_path = tmp_path / "a.tar"
    good = tmp_path / "good.txt"
    good.write_bytes(b"ok")

    with tarfile.open(tar_path, "w") as tf:
        tf.add(good, arcname="good.txt")
        # Inject a path-traversal member without touching the filesystem.
        evil = tarfile.TarInfo(name="../evil.txt")
        evil.size = 0
        tf.addfile(evil)

    with tarfile.open(tar_path, "r") as tf:
        names = [m.name for m in safe_tar_members(tf, tmp_path)]

    assert "good.txt" in names
    assert "../evil.txt" not in names


def test_safe_tar_members_filters_hardlink_target_traversal(tmp_path):
    tar_path = tmp_path / "hardlink.tar"

    with tarfile.open(tar_path, "w") as tf:
        hardlink = tarfile.TarInfo(name="dir/link")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "../outside.txt"
        tf.addfile(hardlink)

    with tarfile.open(tar_path, "r") as tf:
        names = [m.name for m in safe_tar_members(tf, tmp_path)]

    assert "dir/link" not in names


def test_download_sha256_verification_passes(tmp_path, http_server):
    base_url, served_dir = http_server
    payload = b"test data for sha256"
    (served_dir / "blob.bin").write_bytes(payload)
    import hashlib
    expected = hashlib.sha256(payload).hexdigest()

    dest = tmp_path / "dl" / "blob.bin"
    download_file(f"{base_url}/blob.bin", dest, sha256=expected, progress=False)
    assert dest.read_bytes() == payload


def test_download_sha256_mismatch_raises(tmp_path, http_server):
    base_url, served_dir = http_server
    payload = b"some content"
    (served_dir / "bad.bin").write_bytes(payload)

    dest = tmp_path / "dl" / "bad.bin"
    with pytest.raises(AudiokitError, match="SHA-256 mismatch"):
        download_file(
            f"{base_url}/bad.bin", dest, sha256="00" + "0" * 62, progress=False
        )


def test_download_sha256_skips_when_already_matched(tmp_path, http_server):
    base_url, served_dir = http_server
    payload = b"already there"
    (served_dir / "existing.bin").write_bytes(payload)
    import hashlib
    expected = hashlib.sha256(payload).hexdigest()

    dest = tmp_path / "dl" / "existing.bin"
    dest.parent.mkdir()
    dest.write_bytes(payload)  # pre-existing matching file

    # Should return immediately without downloading again
    download_file(f"{base_url}/existing.bin", dest, sha256=expected, progress=False)
    assert dest.read_bytes() == payload
