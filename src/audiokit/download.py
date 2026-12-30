"""Model/file download with integrity verification and safe archive extraction.

Seeded from sherox's ``utils.py``. Uses only the standard library
(``urllib``, ``tarfile``, ``hashlib``) so it adds no third-party dependency.
Progress is written to stderr and can be silenced with ``progress=False``.
"""

import hashlib
import os
import re
import sys
import tarfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Iterator

from ._lock import file_lock
from .errors import AudiokitError

_TIMEOUT = 60  # seconds without any data
_CONTENT_RANGE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", re.IGNORECASE)


def verify_sha256(path: "Path | str", expected: str) -> bool:
    """Return ``True`` if the file at *path* hashes to *expected* (hex)."""
    ok, _ = _sha256_check(path, expected)
    return ok


def sha256_of(path: "Path | str") -> str:
    """Return the SHA-256 hex digest of the file at *path*."""
    return _sha256_digest(Path(path))


def _sha256_check(path: "Path | str", expected: str) -> tuple[bool, str]:
    """Return ``(matches_expected, computed_digest)`` for *path*."""
    path = Path(path)
    if not path.exists():
        return False, ""
    digest = _sha256_digest(path)
    return digest == expected.lower(), digest


def _sha256_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(65536)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def download_file(
    url: str,
    dest: "Path | str",
    *,
    sha256: str = "",
    progress: bool = True,
) -> None:
    """Download ``url`` to ``dest``, resuming a partial download when possible.

    Supports ``http(s)://`` and ``file://`` URLs. The data goes to
    ``<dest>.part``, which becomes ``dest`` only when it is complete, so an
    existing ``dest`` is always a whole file. A later call resumes the partial
    file with an HTTP ``Range`` request. If the server does not answer with
    exactly the missing bytes, the download starts again from zero.

    When *sha256* is provided the digest of the file is verified before it is
    moved to ``dest``, and an existing ``dest`` that matches is not downloaded
    again. Without it, nothing shows that an existing ``dest`` is still the file
    on the server, so every call downloads it.

    Calls for the same ``dest``, from any thread or process, run one after the
    other.

    Raises ``AudiokitError`` on failure, also if the connection stalls or the
    transfer ends early.
    """
    dest = Path(dest)
    if sha256 and verify_sha256(dest, sha256):
        return

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(dest.with_name(f".{dest.name}.lock")) as locked:
            if locked:
                _download_and_publish(url, dest.with_name(dest.name + ".part"), dest, sha256, progress)
                return
            # Without a lock, nobody else may know the partial file, so it can't be resumed.
            part = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
            try:
                _download_and_publish(url, part, dest, sha256, progress)
            finally:
                part.unlink(missing_ok=True)
    except AudiokitError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AudiokitError(f"Download failed: {exc}") from exc


def _download_and_publish(url: str, part: Path, dest: Path, sha256: str, progress: bool) -> None:
    """Download to ``part``, which no other caller may use, and move it to ``dest``."""
    if sha256 and verify_sha256(dest, sha256):
        return  # another caller downloaded it while this one waited
    _download_to(part, url, sha256, progress)
    _raise_if_hash_mismatch(part, dest, sha256)
    os.replace(part, dest)


def _open(url: str, start: int = 0):  # noqa: ANN202
    req = urllib.request.Request(url)
    if start > 0:
        req.add_header("Range", f"bytes={start}-")
    return urllib.request.urlopen(req, timeout=_TIMEOUT)  # noqa: S310 - explicit scheme support


def _open_rest(url: str, start: int):  # noqa: ANN202
    """Request the bytes from ``start`` on. Return ``None`` if the answer can't be used."""
    try:
        response = _open(url, start)
    except urllib.error.HTTPError as exc:
        if exc.code != 416:
            raise
        exc.close()
        return None
    if getattr(response, "status", None) == 206 and not _is_rest(response, start):
        response.close()
        return None
    return response


def _download_to(part: Path, url: str, sha256: str, progress: bool) -> None:
    """Complete ``part``, or download it again from the start if that is not safe."""
    start = part.stat().st_size if part.exists() else 0
    response = _open_rest(url, start) if start else None
    if response is None:
        if start and sha256 and verify_sha256(part, sha256):
            return  # nothing is missing
        start = 0
        response = _open(url)

    with response:
        status = getattr(response, "status", None)  # None if the URL is not HTTP
        if status == 206 and start:
            total_size = _range_of(response)[2]
        elif status in (200, None):
            start, total_size = 0, _body_size(response, url)
        else:
            raise AudiokitError(f"Download failed: unexpected HTTP status {status} for {url}")
        received = _write_response(response, part, start, total_size, progress)
        _finish_progress(progress, total_size)

    if total_size is None or received == total_size:
        return
    if received > total_size:
        part.unlink()
        raise AudiokitError(f"Download failed: received more than {total_size} bytes for {url}")
    raise AudiokitError(
        f"Download incomplete: received {received} of {total_size} bytes "
        f"for {url}. Run it again to resume."
    )


def _range_of(response) -> "tuple[int, int, int] | None":  # noqa: ANN001
    """First byte, last byte and size of the whole file from ``Content-Range``."""
    match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", "").strip())
    return tuple(int(number) for number in match.groups()) if match else None


def _is_rest(response, start: int) -> bool:  # noqa: ANN001
    """Return ``True`` if a 206 response is for all bytes from ``start`` to the end."""
    first, last, total_size = _range_of(response) or (0, 0, 0)
    size = total_size - start
    return (
        first == start <= last == total_size - 1
        and response.headers.get("Content-Length", str(size)).strip() == str(size)
    )


def _body_size(response, url: str) -> "int | None":  # noqa: ANN001
    """``Content-Length``, or ``None`` if the end of the body is marked otherwise."""
    size = response.headers.get("Content-Length")
    if size is None or getattr(response, "chunked", False):
        return None
    if not re.fullmatch("[0-9]+", size.strip()):
        raise AudiokitError(f"Download failed: invalid Content-Length {size!r} for {url}")
    return int(size)


def _write_response(response, part: Path, start: int, total_size: "int | None", progress: bool) -> int:  # noqa: ANN001
    """Write the body from ``start`` on and return the size of the file.

    Stops early, with a size over ``total_size``, if there is more data than announced.
    """
    downloaded = start
    with part.open("r+b" if start else "wb") as f:
        f.seek(start)
        while chunk := response.read(8192):
            downloaded += len(chunk)
            if total_size is not None and downloaded > total_size:
                break
            f.write(chunk)
            _write_progress(downloaded, total_size, progress)
    return downloaded


def _write_progress(downloaded: int, total_size: "int | None", progress: bool) -> None:
    if not progress or not total_size:
        return
    pct = min(100, downloaded * 100 // total_size)
    sys.stderr.write(f"\r  {pct}%")
    sys.stderr.flush()


def _finish_progress(progress: bool, total_size: "int | None") -> None:
    if progress and total_size:
        sys.stderr.write("\n")
        sys.stderr.flush()


def _raise_if_hash_mismatch(part: Path, dest: Path, sha256: str) -> None:
    if not sha256:
        return
    ok, got = _sha256_check(part, sha256)
    if ok:
        return
    part.unlink()  # resuming it could never succeed
    raise AudiokitError(
        f"SHA-256 mismatch for {dest}: expected {sha256}, got {got}"
    )

def safe_tar_members(tf: tarfile.TarFile, dest_dir: "Path | str") -> Iterator[tarfile.TarInfo]:
    """Yield only members safe to extract into ``dest_dir``.

    Emulates the guarantees of ``filter="data"`` on Python < 3.12:
    rejects path traversal, device/special files, and links whose target
    escapes ``dest_dir``.
    """
    dest_dir = Path(dest_dir)
    dest_resolved = dest_dir.resolve()

    def _escapes(path: Path) -> bool:
        try:
            path.resolve().relative_to(dest_resolved)
        except ValueError:
            return True
        return False

    for member in tf.getmembers():
        if member.isdev():
            continue
        if _escapes(dest_dir / member.name):
            continue
        if member.issym():
            link_base = (dest_dir / member.name).parent
            if _escapes(link_base / member.linkname):
                continue
        elif member.islnk():
            if _escapes(dest_dir / member.linkname):
                continue
        yield member
