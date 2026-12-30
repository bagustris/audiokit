"""Model/file download with integrity verification and safe archive extraction.

Seeded from sherox's ``utils.py``. Uses only the standard library
(``urllib``, ``tarfile``, ``hashlib``) so it adds no third-party dependency.
Progress is written to stderr and can be silenced with ``progress=False``.
"""

import hashlib
import os
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

from .errors import AudiokitError

_TIMEOUT = 60  # seconds without any data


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
    file with an HTTP ``Range`` request; servers that ignore it (returning
    ``200`` instead of ``206``) trigger a clean restart.

    When *sha256* is provided the digest of the file is verified before it is
    moved to ``dest``, and an existing ``dest`` that matches is not downloaded
    again. Without it, that needs a server that supports ``Range`` and reports
    the size of the existing file.

    Raises ``AudiokitError`` on failure, also if the connection stalls or the
    transfer ends early.
    """
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    if sha256 and verify_sha256(dest, sha256):
        return

    try:
        if not sha256 and not part.exists() and _is_complete(url, dest):
            return
        _download_to(part, url, progress)
        _raise_if_hash_mismatch(part, dest, sha256)
        os.replace(part, dest)
    except AudiokitError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AudiokitError(f"Download failed: {exc}") from exc


def _open(url: str, start: int):  # noqa: ANN202
    req = urllib.request.Request(url)
    if start > 0:
        req.add_header("Range", f"bytes={start}-")
    return urllib.request.urlopen(req, timeout=_TIMEOUT)  # noqa: S310 - explicit scheme support


def _is_complete(url: str, dest: Path) -> bool:
    """Return ``True`` if the server has nothing after the end of ``dest``."""
    size = dest.stat().st_size if dest.exists() else 0
    if not size or url.startswith("file:"):
        return False
    try:
        with _open(url, size):
            return False
    except urllib.error.HTTPError as exc:
        return exc.code == 416 and _total_size(exc.headers) == size


def _download_to(part: Path, url: str, progress: bool) -> None:
    start = part.stat().st_size if part.exists() else 0
    try:
        response = _open(url, start)
    except urllib.error.HTTPError as exc:
        if exc.code != 416 or not start:
            raise
        if _total_size(exc.headers) == start:
            return  # nothing is missing
        start = 0
        response = _open(url, start)

    with response:
        if getattr(response, "status", None) != 206:
            start = 0
        total_size = _total_size(response.headers)
        _write_response(response, part, start, total_size, progress)
        _finish_progress(progress, total_size)
    received = part.stat().st_size
    if total_size > 0 and received != total_size:
        raise AudiokitError(
            f"Download incomplete: received {received} of {total_size} bytes "
            f"for {url}. Run it again to resume."
        )


def _total_size(headers) -> int:  # noqa: ANN001
    """Size of the whole file, or 0 if the server does not tell."""
    size = headers.get("Content-Range", "").split("/")[-1] or headers.get("Content-Length", "")
    return int(size) if size.isdigit() else 0


def _write_response(response, part: Path, start: int, total_size: int, progress: bool) -> None:  # noqa: ANN001
    part.parent.mkdir(parents=True, exist_ok=True)
    with part.open("ab" if start > 0 else "wb") as f:
        downloaded = start
        while True:
            chunk = response.read(8192)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            _write_progress(downloaded, total_size, progress)


def _write_progress(downloaded: int, total_size: int, progress: bool) -> None:
    if not progress or total_size <= 0:
        return
    pct = min(100, downloaded * 100 // total_size)
    sys.stderr.write(f"\r  {pct}%")
    sys.stderr.flush()


def _finish_progress(progress: bool, total_size: int) -> None:
    if progress and total_size > 0:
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
