"""Model/fixture integrity verification.

Provides a lightweight manifest format (JSON mapping model_path → sha256_hex)
that can be bundled with a release and verified at runtime.

Seeded from the ``INTEGRITY.md`` proposal in the cross-repo analysis (§5.1).
Uses standard library only (``json``, ``hashlib``).
"""

import json
from pathlib import Path
from typing import Dict

from .download import _sha256_check, sha256_of
from .errors import AudiokitError

# ── Manifest schema ──────────────────────────────────────────────────────────
# A manifest is a JSON file with this structure:
#
# {
#   "$schema": "https://raw.githubusercontent.com/bagustris/audiokit/main/integrity-schema.json",
#   "producing_tool": "sherox 0.8.0",
#   "producing_tool_version": "0.8.0",
#   "created_at": "2026-06-10T00:00:00",
#   "files": {
#     "models/silero_vad.onnx": {
#       "sha256": "abc123...",
#       "source_url": "https://github.com/k2-fsa/...",
#       "format": "onnx",
#       "size": 1234567
#     },
#     "models/cough_classifier.json": {
#       "sha256": "def456...",
#       "source_url": "",
#       "format": "xgboost-json",
#       "size": 12345
#     }
#   },
#   "feature_contract": {
#     "version": "0.2.0",
#     "n_features": 68,
#     "groups": { ... }
#   }
# }


def create_manifest(
    root_dir: "Path | str",
    *,
    producing_tool: str = "audiokit",
    producing_tool_version: str = "",
) -> dict:
    """Walk *root_dir*, compute SHA-256 for every file, return a manifest dict.

    The returned dict can be serialised with ``json.dump`` to create a
    ``manifest.json`` that ``verify_integrity`` later consumes. Hidden files and
    a ``manifest.json`` directly in *root_dir* are left out: that is the manifest
    of an earlier run, which will be overwritten.
    """
    root = Path(root_dir)
    files: Dict[str, dict] = {}
    for path in sorted(root.rglob("*")):
        if path == root / "manifest.json":
            continue
        if path.is_file() and not path.name.startswith("."):
            rel = str(path.relative_to(root))
            files[rel] = {
                "sha256": sha256_of(path),
                "source_url": "",
                "format": _guess_format(path),
                "size": path.stat().st_size,
            }

    return {
        "$schema": "",
        "producing_tool": producing_tool,
        "producing_tool_version": producing_tool_version,
        "files": files,
    }


def verify_integrity(
    manifest_path: "Path | str",
    root_dir: "Path | str",
    *,
    strict: bool = True,
) -> bool:
    """Verify every file listed in *manifest_path* against *root_dir*.

    Returns ``True`` if every file exists and its SHA-256 matches.
    Raises ``AudiokitError`` listing all mismatches when *strict* is True
    (default); otherwise returns ``False`` on the first mismatch.
    """
    manifest = _load_manifest(Path(manifest_path))
    root = Path(root_dir)

    errors: list[str] = []
    for rel_path, info in manifest.get("files", {}).items():
        error = _check_file(root, rel_path, info)
        if error is None:
            continue
        errors.append(error)
        if not strict:
            break

    if not errors:
        return True
    if strict:
        raise AudiokitError("Integrity check failed:\n  " + "\n  ".join(errors))
    return False


def _check_file(root: Path, rel_path: str, info: dict) -> "str | None":
    """Return an error message for *rel_path* under *root*, or ``None`` if OK."""
    full_path = root / rel_path
    if not full_path.exists():
        return f"MISSING: {rel_path}"

    expected = info.get("sha256", "")
    if not expected:
        return None
    ok, got = _sha256_check(full_path, expected)
    if ok:
        return None
    return f"SHA-256 MISMATCH: {rel_path} (expected {expected[:16]}..., got {got[:16]}...)"


def _load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        raise AudiokitError(f"Manifest file not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as exc:
        raise AudiokitError(f"Failed to parse manifest JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise AudiokitError("Invalid manifest format: expected a JSON object.")
    return manifest


def _guess_format(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".onnx": "onnx",
        ".json": "xgboost-json",
        ".pkl": "pickle",
        ".pickle": "pickle",
        ".pt": "torch",
        ".bin": "binary",
        ".wav": "wav",
        ".flac": "flac",
        ".mp3": "mp3",
    }.get(ext, "unknown")


__all__ = [
    "create_manifest",
    "verify_integrity",
]
