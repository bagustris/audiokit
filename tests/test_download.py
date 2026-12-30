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


def test_download_restart_when_server_ignores_range(server, tmp_path):
    payload = b"0123456789" * 500
    server.respond = lambda handler: handler.reply(200, payload, {"Content-Length": len(payload)})
    dest = tmp_path / "blob.bin"
    (tmp_path / "blob.bin.part").write_bytes(payload[:7])

    download_file(server.url, dest, sha256=hashlib.sha256(payload).hexdigest(), progress=False)

    assert [request[0] for request in server.requests] == ["bytes=7-"]
    assert dest.read_bytes() == payload


def test_download_file_url_restarts_partial_destination(tmp_path):
    payload = b"file-url payload" * 100
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    dest = tmp_path / "dest.bin"
    dest.write_bytes(b"partial")

    download_file(source.as_uri(), dest, progress=False)

    assert dest.read_bytes() == payload


def test_download_bad_url_raises(tmp_path):
    with pytest.raises(AudiokitError):
        download_file("http://127.0.0.1:1/nope.bin", tmp_path / "nope.bin", progress=False)


def _reply_from_file(handler):
    """Send ``server.payload`` as RFC 9110 says, but at most ``server.limit`` bytes of it."""
    server = handler.server
    data, size = server.payload, len(server.payload)
    headers = {"ETag": server.etag} if server.etag else {}
    range_, if_range = server.requests[-1]
    if range_ is None or if_range not in (None, server.etag):
        handler.reply(200, data[:server.limit], {"Content-Length": size, **headers})
        return
    start = int(re.fullmatch(r"bytes=(\d+)-", range_)[1])
    if start >= size:
        handler.reply(416, b"", {"Content-Range": f"bytes */{size}", "Content-Length": 0})
        return
    headers |= {"Content-Range": f"bytes {start}-{size - 1}/{size}", "Content-Length": size - start}
    handler.reply(206, data[start:start + server.limit], headers)


@pytest.fixture
def range_server(server):
    """Serves ``payload`` with ``Range`` and ``If-Range`` support."""
    server.payload, server.etag, server.limit = bytes(range(256)) * 800, '"v1"', 10**9
    server.respond = _reply_from_file
    return server


def test_download_that_ends_early_is_an_error_and_can_be_resumed(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    range_server.limit = 100_000
    with pytest.raises(AudiokitError, match="received 100000 of 204800 bytes"):
        download_file(range_server.url, dest, progress=False)
    assert not dest.exists()

    range_server.limit = 10**9
    download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == range_server.payload
    assert range_server.requests == [(None, None), ("bytes=100000-", '"v1"')]
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_download_failure_keeps_the_existing_file(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"old model")
    range_server.limit = 10
    with pytest.raises(AudiokitError, match="incomplete"):
        download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == b"old model"


def test_existing_file_is_downloaded_again_without_a_checksum(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"x" * len(range_server.payload))       # the size proves nothing
    download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == range_server.payload


def test_partial_file_of_an_earlier_version_at_dest_is_replaced(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(range_server.payload[:1000])
    download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == range_server.payload


def test_complete_partial_file_is_only_moved(range_server, tmp_path):
    part = tmp_path / "model.onnx.part"                      # stopped before the rename
    part.write_bytes(range_server.payload)
    sha256 = hashlib.sha256(range_server.payload).hexdigest()
    download_file(range_server.url, tmp_path / "model.onnx", sha256=sha256, progress=False)
    assert range_server.requests == [("bytes=204800-", None)]  # answered with 416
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


def _interrupt(server, dest, **kwargs):
    """Let a download of the current file end after 1000 bytes."""
    server.limit = 1000
    with pytest.raises(AudiokitError, match="received 1000 of"):
        download_file(server.url, dest, progress=False, **kwargs)
    server.limit = 10**9
    server.requests.clear()


@pytest.mark.parametrize("size", [204_800, 300_000, 5000, 1000, 10])
@pytest.mark.parametrize("with_sha256", [False, True])
def test_file_that_changed_after_the_interruption_is_restarted(range_server, tmp_path, size, with_sha256):
    dest = tmp_path / "model.onnx"
    _interrupt(range_server, dest)
    range_server.payload, range_server.etag = b"n" * size, '"v2"'
    sha256 = hashlib.sha256(range_server.payload).hexdigest() if with_sha256 else ""
    download_file(range_server.url, dest, sha256=sha256, progress=False)
    assert range_server.requests == [("bytes=1000-", '"v1"')]  # answered with the whole file
    assert dest.read_bytes() == range_server.payload
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


@pytest.mark.parametrize("etag", ['"v2"', 'W/"v1"', None])
def test_range_answer_without_the_same_etag_is_not_used(server, range_server, tmp_path, etag):
    dest = tmp_path / "model.onnx"
    _interrupt(range_server, dest)
    range_server.payload, range_server.etag = b"n" * 204_800, etag

    def ignore_if_range(handler):
        server.requests[-1] = (server.requests[-1][0], None)
        _reply_from_file(handler)

    server.respond = ignore_if_range
    download_file(server.url, dest, progress=False)
    assert server.requests == [("bytes=1000-", None), (None, None)]
    assert dest.read_bytes() == range_server.payload


@pytest.mark.parametrize("etag", [None, 'W/"v1"', "v1", '"v"1"'])
def test_partial_file_without_a_strong_etag_is_restarted(range_server, tmp_path, etag):
    dest = tmp_path / "model.onnx"
    range_server.etag = etag
    _interrupt(range_server, dest)
    range_server.payload = b"n" * 204_800
    download_file(range_server.url, dest, progress=False)
    assert range_server.requests == [(None, None)]
    assert dest.read_bytes() == range_server.payload


def test_partial_file_without_a_strong_etag_is_resumed_with_a_checksum(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    sha256 = hashlib.sha256(range_server.payload).hexdigest()
    range_server.etag = None
    _interrupt(range_server, dest, sha256=sha256)
    download_file(range_server.url, dest, sha256=sha256, progress=False)
    assert range_server.requests == [("bytes=1000-", None)]
    assert dest.read_bytes() == range_server.payload


@pytest.mark.parametrize("with_sha256", [False, True])
def test_partial_file_of_another_url_is_restarted(range_server, tmp_path, with_sha256):
    dest = tmp_path / "model.onnx"
    _interrupt(range_server, dest)
    range_server.payload = b"n" * 204_800                    # with the same ETag
    sha256 = hashlib.sha256(range_server.payload).hexdigest() if with_sha256 else ""
    download_file(range_server.url + "?v=2", dest, sha256=sha256, progress=False)
    assert range_server.requests == [(None, None)]
    assert dest.read_bytes() == range_server.payload


def test_source_of_an_older_partial_file_is_not_used(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    _interrupt(range_server, dest)
    first, range_server.payload, range_server.etag = range_server.payload, b"n" * 204_800, None
    range_server.limit = 1000
    with pytest.raises(AudiokitError, match="received 1000 of"):
        download_file(range_server.url + "?v=2", dest, progress=False)

    range_server.payload, range_server.etag, range_server.limit = first, '"v1"', 10**9
    download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == first


@pytest.mark.parametrize("target, resumed", [("/v2/model.onnx", False), ("/v1/model.onnx?sig=2", True)])
def test_partial_file_is_resumed_only_from_the_same_redirect_target(
    range_server, tmp_path, target, resumed
):
    def respond(handler):
        if handler.path == "/model.onnx":
            return handler.reply(302, b"", {"Location": range_server.target, "Content-Length": 0})
        _reply_from_file(handler)

    dest = tmp_path / "model.onnx"
    range_server.respond, range_server.target = respond, "/v1/model.onnx?sig=1"
    _interrupt(range_server, dest)
    range_server.target = target
    if not resumed:                                          # another file with the same ETag and size
        range_server.payload = b"n" * 204_800
    download_file(range_server.url, dest, progress=False)
    assert dest.read_bytes() == range_server.payload
    assert ((None, None) in range_server.requests) is not resumed


@pytest.mark.parametrize("source", [
    None, "", "[]", "{}",
    '{"url_sha256": "", "final_url_sha256": "", "etag": "\\"v1\\"", "size": "8"}',
    '{"url_sha256": "", "final_url_sha256": "", "etag": 1, "size": 8}',
    '{"url_sha256": "", "final_url_sha256": "", "etag": "\\"v1\\"", "size": 8}',
])
def test_partial_file_of_unknown_origin_is_restarted(range_server, tmp_path, source):
    dest = tmp_path / "model.onnx"
    (tmp_path / "model.onnx.part").write_bytes(b"x" * len(range_server.payload))
    if source is not None:
        (tmp_path / "model.onnx.part.json").write_text(source)
    download_file(range_server.url, dest, progress=False)
    assert range_server.requests == [(None, None)]
    assert dest.read_bytes() == range_server.payload
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


@pytest.mark.parametrize("changed", [False, True])
def test_complete_partial_file_is_confirmed_by_the_server(range_server, monkeypatch, tmp_path, changed):
    dest = tmp_path / "model.onnx"

    def replace(src, dst):
        raise PermissionError("file is in use")

    with monkeypatch.context() as patch:
        patch.setattr("audiokit.download.os.replace", replace)
        with pytest.raises(AudiokitError, match="file is in use"):
            download_file(range_server.url, dest, progress=False)
    range_server.requests.clear()
    if changed:
        range_server.payload, range_server.etag = b"n" * 204_800, '"v2"'

    download_file(range_server.url, dest, progress=False)
    assert range_server.requests == [("bytes=204799-", '"v1"')]  # only the last byte
    assert dest.read_bytes() == range_server.payload
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_wrong_checksum_keeps_the_existing_file(range_server, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"old model")
    sha256 = hashlib.sha256(b"n" * 204_800).hexdigest()
    _interrupt(range_server, dest, sha256=sha256)
    with pytest.raises(AudiokitError, match="SHA-256 mismatch"):
        download_file(range_server.url, dest, sha256=sha256, progress=False)
    assert dest.read_bytes() == b"old model"
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]

    range_server.payload = b"n" * 204_800
    download_file(range_server.url, dest, sha256=sha256, progress=False)
    assert range_server.requests[-1] == (None, None)
    assert dest.read_bytes() == range_server.payload


def test_secrets_in_the_url_are_not_stored(range_server, tmp_path):
    range_server.limit = 1000
    with pytest.raises(AudiokitError):
        download_file(range_server.url + "?token=secret", tmp_path / "model.onnx", progress=False)
    assert "secret" not in (tmp_path / "model.onnx.part.json").read_text()


PAYLOAD = b"CCCCdddd"
WHOLE = (200, PAYLOAD, {"Content-Length": 8})
CUT = (200, b"CCCC", {"Content-Length": 8})                  # leaves 4 bytes in the partial file


def _reply_with(server, *replies):
    """Answer the next requests with *replies*, all from the same version of the file."""
    replies = list(replies)

    def respond(handler):
        status, body, headers = replies.pop(0)
        handler.reply(status, body, {"ETag": '"v1"', **headers})

    server.requests.clear()
    server.respond = respond


@pytest.fixture
def interrupted(server, tmp_path):
    """A download that ended after 4 of 8 bytes, with an older file at ``dest``."""
    dest = tmp_path / "model.onnx"
    _reply_with(server, CUT)
    with pytest.raises(AudiokitError, match="received 4 of 8 bytes"):
        download_file(server.url, dest, progress=False)
    dest.write_bytes(b"old model")
    return dest


@pytest.mark.parametrize("status, body, headers", [
    pytest.param(206, b"CCCC", {"Content-Range": "bytes 0-3/8"}, id="other start"),
    pytest.param(206, b"dd", {"Content-Range": "bytes 4-5/8"}, id="not up to the end"),
    pytest.param(206, b"dd", {"Content-Range": "bytes 4-5/*"}, id="unknown size, short"),
    pytest.param(206, b"dddd", {"Content-Range": "bytes 4-7/*"}, id="unknown size"),
    pytest.param(206, b"dddd", {}, id="no Content-Range"),
    pytest.param(206, b"dddd", {"Content-Range": "items 4-7/8"}, id="other unit"),
    pytest.param(206, b"dddd", {"Content-Range": "bytes 4-/8"}, id="malformed"),
    pytest.param(206, b"", {"Content-Range": "bytes 4-3/8"}, id="reversed"),
    pytest.param(206, b"ddddd", {"Content-Range": "bytes 4-8/8"}, id="end after the size"),
    pytest.param(206, b"ddd", {"Content-Range": "bytes 4-7/8"}, id="other Content-Length"),
    pytest.param(416, b"err!", {}, id="416 without size"),
    pytest.param(416, b"", {"Content-Range": "bytes */4"}, id="416 with the size of the partial file"),
    pytest.param(200, b"dddd", {"Content-Range": "bytes 4-7/8"}, id="range with status 200"),
    pytest.param(403, b"no", {}, id="refused"),
])
def test_unusable_answer_to_a_range_request_restarts(server, interrupted, status, body, headers):
    _reply_with(server, (status, body, {"Content-Length": len(body), **headers}), WHOLE)
    download_file(server.url, interrupted, progress=False)
    assert [request[0] for request in server.requests] == ["bytes=4-", None]
    assert interrupted.read_bytes() == PAYLOAD


@pytest.mark.parametrize("body, content_range", [
    (b"dd", "bytes 6-7/8"),
    (b"ddddEE", "bytes 4-9/10"),
])
def test_wrong_range_is_noticed_without_content_length(server, interrupted, body, content_range):
    _reply_with(server, (206, body, {"Content-Range": content_range}), WHOLE)
    download_file(server.url, interrupted, progress=False)
    assert [request[0] for request in server.requests] == ["bytes=4-", None]
    assert interrupted.read_bytes() == PAYLOAD


def test_partial_file_is_kept_if_the_server_is_overloaded(server, interrupted):
    rest = (206, b"dddd", {"Content-Range": "bytes 4-7/8", "Content-Length": 4})
    _reply_with(server, (503, b"later", {}), rest)
    with pytest.raises(AudiokitError, match="503"):
        download_file(server.url, interrupted, progress=False)
    download_file(server.url, interrupted, progress=False)
    assert [request[0] for request in server.requests] == ["bytes=4-", "bytes=4-"]
    assert interrupted.read_bytes() == PAYLOAD


def test_range_answer_that_ends_early_can_be_resumed_again(server, interrupted):
    _reply_with(
        server,
        (206, b"dd", {"Content-Range": "bytes 4-7/8", "Content-Length": 4}),
        (206, b"dd", {"Content-Range": "bytes 6-7/8", "Content-Length": 2}),
    )
    with pytest.raises(AudiokitError, match="received 6 of 8 bytes"):
        download_file(server.url, interrupted, progress=False)
    assert interrupted.read_bytes() == b"old model"
    download_file(server.url, interrupted, progress=False)
    assert [request[0] for request in server.requests] == ["bytes=4-", "bytes=6-"]
    assert interrupted.read_bytes() == PAYLOAD


def test_range_answer_with_too_much_data_is_discarded(server, interrupted):
    _reply_with(server, (206, b"ddddEE", {"Content-Range": "bytes 4-7/8"}), WHOLE)
    with pytest.raises(AudiokitError, match="more than 8 bytes"):
        download_file(server.url, interrupted, progress=False)
    assert interrupted.read_bytes() == b"old model"
    download_file(server.url, interrupted, progress=False)
    assert [request[0] for request in server.requests] == ["bytes=4-", None]
    assert interrupted.read_bytes() == PAYLOAD


@pytest.mark.parametrize("status, body, headers, message", [
    (204, b"", {}, "status 204"),
    (206, PAYLOAD, {"Content-Range": "bytes 0-7/8", "Content-Length": 8}, "status 206"),
    (200, PAYLOAD, {"Content-Length": "8x"}, "invalid Content-Length"),
])
def test_unexpected_answer_to_a_plain_request_is_an_error(
    server, tmp_path, status, body, headers, message
):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"old model")
    _reply_with(server, (status, body, headers))
    with pytest.raises(AudiokitError, match=message):
        download_file(server.url, dest, progress=False)
    assert server.requests == [(None, None)]
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]
    assert dest.read_bytes() == b"old model"


def test_unexpected_status_for_a_range_request_is_an_error(server, interrupted):
    _reply_with(server, (204, b"", {}))
    with pytest.raises(AudiokitError, match="status 204"):
        download_file(server.url, interrupted, progress=False)
    assert interrupted.read_bytes() == b"old model"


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
