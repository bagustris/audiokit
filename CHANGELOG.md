# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `inspect_audio` measures one audio file, and `audit_dataset` checks a whole dataset:
  statistics, quality warnings with configurable limits, duplicates, and identical audio
  or common speakers in several splits. Reports as text, JSON and CSV. See `docs/audit.md`.
- The command `audiokit audit` (also `python -m audiokit audit`), the first command of the
  package.
- `render_mic_level` accepts an optional `suffix`, shown after the energy value
  (e.g. a running event count).
- Tests for `render_mic_level`.
- `read_wav(..., channels="mix")` averages the channels of a stereo file, and
  `channels="first"` takes the first one. The default is still an error.

### Changed
- `download_file` writes to `<dest>.part` and moves it to `dest` when it is complete
  and its SHA-256 matches, so an existing `dest` is always a whole file. A partial
  file that an earlier version left at `dest` is downloaded again when
  `download_file` is called; if your code skips existing files, delete it once.
- Without `sha256`, `download_file` always downloads an existing `dest` again. The
  size alone does not show that it is still the file on the server.
- `read_segments_csv` raises `AudiokitError` with the line number when `start` or
  `end` is missing (was a `TypeError`) or not a number (was returned as text).
- `create_manifest` leaves out a `manifest.json` directly in the directory. It listed
  the manifest of the previous run, so that verification failed after a second run.

### Fixed
- `download_file` reported success when the connection ended early and no `sha256`
  was given, and waited forever on a stalled connection (now 60 s).
- `download_file` resumed a partial file without checking where it came from. If the
  file on the server had changed, or the URL was another one, the result was a mix of
  both. Without `sha256`, it now resumes only if the URL is the same and the server
  confirms the strong `ETag` and size recorded in `<dest>.part.json`.
- `download_file` accepted wrong bytes when the server answered a resume request
  with another range than the missing one, and an empty file for `204 No Content`.
  It now checks `Content-Range`, `Content-Length` and the status, and starts again
  from zero or raises `AudiokitError`.
- `download_file` could damage a file that another thread or process had just
  verified and moved to the same `dest`. Calls for the same `dest` now run one after
  the other, with a lock file `.<name>.lock` next to it that is removed at the end.
  If the lock file belongs to another user or the file system does not support locks,
  the lock file stays, and each call uses a partial file of its own that can't be resumed.
- `download_file` failed on every call after an interruption if the server refused
  `Range` requests, for example with 403, until the partial file was deleted by hand.
- `energy_vad` lost many events that were still going on at the end of the signal,
  and short ones near the start or end.
- `run_cli` prints the error message to stderr before it exits with 1.
- `FeatureContract.to_toml` wrote files that could not be read, or were read
  differently, for names with dots, spaces or characters outside ASCII.
- `scaler_from_json` reads a `StandardScaler` with `with_std=False`.
- `render_mic_level` draws its bar with ASCII `#` instead of `█`, which raised
  `UnicodeEncodeError` on cp932, cp1252, and ASCII stdouts and could be drawn
  double-width by CJK terminals.
- `render_mic_level` cuts or pads its line to the terminal width, so a long
  suffix no longer wraps and a shorter one no longer leaves stale text behind.

## [0.2.0] - 2026-06-10

### Added
- Priority 2 infrastructure: SHA-256 verification for downloads, `sha256_of`,
  `verify_sha256`, `create_manifest`, and `verify_integrity`.
- Priority 2 shared synthetic audio factories in `audiokit.testing`.
- Priority 3 feature contracts via `FeatureContract` and `read_contract`.
- Priority 3 audformat-compatible segment CSV helpers: `write_segments_csv`,
  `read_segments_csv`, and `segments_to_audformat_index`.
- Priority 3 portable scaler helpers: `NumpyStandardScaler`, `scaler_to_json`,
  and `scaler_from_json`.
- Additional tests covering integrity manifests, feature contracts, segment CSV,
  scaler JSON, shared fixtures, SHA-256 downloads, TOML round-trips, malformed
  manifests, malformed scaler JSON, and malformed segment times.
- Reviewer-feedback hardening: feature-count validation, TOML table ordering,
  parent-directory creation for segment CSV output, defensive audformat index
  conversion, manifest parse errors wrapped as `AudiokitError`, and StandardScaler
  `with_mean`/`with_std` preservation.

### Changed
- `download_file` now accepts optional `sha256=` and skips re-download when an
  existing file already matches the expected digest.
- Public version bumped to `0.2.0`.

## [0.1.0] - 2026-06-10

### Added
- Initial installable `src`-layout `audiokit` package for shared,
  purpose-neutral audio plumbing.
- Audio I/O helpers: `read_wav`, `wav_duration`, `resample`, `mic_stream`, and
  `pipe_stream`.
- Download helpers: resumable `download_file` for `http(s)://` and `file://`
  URLs, plus `safe_tar_members` for path-traversal-safe tar extraction.
- Energy-based event detection with `energy_vad`, returning sample-index
  segments and a boolean mask.
- SNR utilities: `SNREstimator`, `estimate_snr`, and `compute_snr`.
- CLI support helpers: `render_mic_level`, `run_cli`, and the shared
  `AudiokitError` exception.
- Offline regression tests covering audio I/O, downloads, tar filtering, VAD,
  SNR, and public package exports.

### Fixed
- `energy_vad` compares signal power to `RMS^2` thresholds, keeping detection
  behavior scale-invariant.
- `download_file` restarts `file://` downloads cleanly when the destination is a
  partial file.
- `safe_tar_members` rejects hardlinks whose resolved targets escape the
  extraction root.
