# audiokit

**Purpose-neutral audio plumbing** — the small, dependency-light building blocks
(audio I/O, resampling, energy-VAD, SNR, dataset audit, model download, integrity
verification, feature contracts, segment CSV export, scaler JSON) that
[`coughkit`](../coughkit), [`sherox`](../sherox), and [`nkululeko`](../nkululeko)
each currently re-implement on their own.

This package is the concrete first step from
[`cross_repo_analysis.md`](../cross_repo_analysis.md) §4(B): extract **only** the
mechanical, task-neutral code into one tested library, so the other repos can
depend on it instead of duplicating it. sherox already does, for resampling and safe
tar extraction.

> Scope guardrail: audiokit holds *plumbing only*. Task logic (cough classifier,
> sherpa-onnx/NeMo engines, nkululeko feature extractors) stays in its home repo.
> Heavy backends (sherpa-onnx, torch, transformers, NeMo) are deliberately **not**
> dependencies here.

## Install

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'        # dev = pytest
uv pip install -e '.[dev,mic]'    # add 'mic' for live microphone capture (sounddevice)
```

Core dependencies are only `numpy`, `scipy`, and `soundfile`. `sounddevice` is an
optional `[mic]` extra because it needs a system PortAudio library and only
`mic_stream` uses it (lazily imported with a clear error if absent).

## Public API

```python
from audiokit import (
    read_wav, wav_duration, mic_stream, pipe_stream, resample,   # io
    download_file, safe_tar_members, sha256_of, verify_sha256,    # download
    verify_integrity, create_manifest,                            # integrity
    FeatureContract, read_contract,                               # contracts
    write_segments_csv, read_segments_csv,                        # segment CSV
    NumpyStandardScaler, scaler_from_json, scaler_to_json,         # scalers
    energy_vad,                                                   # vad
    SNREstimator, estimate_snr, compute_snr,                      # snr
    inspect_audio, audit_dataset,                                 # audit
    AuditThresholds, AudioReport, DatasetReport,
    render_mic_level, run_cli,                                    # cli
    AudiokitError,                                                # errors
)
```

| Module | Function/Class | What it does | Seeded from |
|--------|----------------|--------------|-------------|
| `audiokit.io` | `read_wav` | Stream a file as mono float32 chunks; resamples once (no block artifacts) when rates differ. Stereo is an error unless `channels="mix"` or `"first"` | sherox `audio.py` |
| | `wav_duration` | Duration in seconds without decoding | sherox |
| | `resample` | Polyphase Kaiser (β=14, ~90 dB) resample; linear fallback | sherox |
| | `mic_stream` | Callback+queue microphone capture (needs `[mic]`) | sherox |
| | `pipe_stream` | Raw 16-bit PCM from a stream/stdin → float32 chunks (injectable for tests) | sherox |
| `audiokit.download` | `download_file` | `http(s)://`/`file://` download with resume + optional SHA-256 verification; `dest` appears only when complete (`<dest>.part` until then). Safe to call for the same `dest` from several threads or processes | sherox `utils.py` + Priority 2 |
| | `sha256_of` / `verify_sha256` | File digest helpers used by model integrity manifests | Priority 2 |
| | `safe_tar_members` | Path-traversal-safe tar member filter (`filter="data"` for Py<3.12) | sherox |
| `audiokit.integrity` | `create_manifest` / `verify_integrity` | Shared manifest format for model/fixture integrity | Priority 2 / §7.5 |
| `audiokit.contract` | `FeatureContract` / `read_contract` | Machine-readable feature-vector contract (e.g. coughkit 68 features) | Priority 3 / §4.3 |
| `audiokit.segment` | `write_segments_csv` / `read_segments_csv` / `segments_to_audformat_index` | Audformat-compatible segment CSV bridge for sherox/coughkit → nkululeko | Priority 3 / §5.3 |
| `audiokit.scaler` | `NumpyStandardScaler` / `scaler_to_json` / `scaler_from_json` | Portable JSON scaler export/load without sklearn at inference | coughkit pattern / §6.5 |
| `audiokit.vad` | `energy_vad` | Hysteresis-comparator event detector for **any** high-energy events (coughs, claps, impulses); returns sample-index segments + boolean mask | coughkit `segment_cough` |
| `audiokit.snr` | `SNREstimator` / `estimate_snr` | Percentile log-energy SNR (general; no segmentation needed) | nkululeko `estimate_snr.py` |
| | `compute_snr` | Mask-based RMS(event)/RMS(background) SNR via `energy_vad` | coughkit `compute_SNR` |
| `audiokit.inspection` | `inspect_audio` / `AuditThresholds` | Format, level, DC offset, clipping, silence, SNR, non-finite samples and hashes of one file, in bounded memory; empty, unreadable and corrupted files are reported, not raised | — |
| `audiokit.audit` | `audit_dataset` | Statistics, warnings, duplicates, and leakage between splits for a directory; text, JSON and CSV reports. Also the command `audiokit audit` | — |
| `audiokit.cli` | `render_mic_level` | In-place RMS level bar for mic feedback | sherox |
| | `run_cli` | Map `AudiokitError`→message on stderr + exit 1, `KeyboardInterrupt`→exit 130 | sherox |

## Examples

```python
import numpy as np
from audiokit import read_wav, energy_vad, estimate_snr, compute_snr

# 1) Stream a mono WAV as 100 ms float32 chunks at 16 kHz
chunks = list(read_wav("audio.wav", target_sr=16000, chunk_size=0.1))
signal = np.concatenate(chunks)

# 2) Detect high-energy events (coughs, claps, …) — pure NumPy, no model
segments, mask = energy_vad(signal, 16000)   # segments: [(start_idx, end_idx), ...]

# 3) Estimate SNR two ways
print(estimate_snr(signal, 16000))           # percentile log-energy method
print(compute_snr(signal, 16000))            # event-vs-background mask method
```

```python
# Download a model with resume support + SHA-256 verification
from audiokit import download_file
download_file(
    "https://example.com/model.onnx",
    "models/model.onnx",
    sha256="<expected-sha256-hex>",
)
```

Pass `sha256` whenever you can. Without it, every call downloads the file again, and an
interrupted download is resumed only if the server confirms with a strong `ETag` that the
file has not changed. If the server sends a strong `ETag`, a resume needs the same URL and
`ETag` with `sha256` too.

```python
# Write a segment bridge CSV (sherox/coughkit -> nkululeko)
from audiokit import write_segments_csv
write_segments_csv("segments.csv", [
    {"source_file": "meeting.wav", "start": 1.23, "end": 2.34, "segment_file": "seg_0000.wav"}
])
```

```python
# Define and validate a model feature contract
from audiokit import FeatureContract
contract = FeatureContract(n_features=3, feature_names=["mfcc0", "mfcc1", "zcr"])
contract.validate_model_feature_names(["mfcc0", "mfcc1", "zcr"])
```

## Dataset audit

Check a dataset before you train or evaluate a model on it:

```bash
audiokit audit ./dataset --recursive --output report.json --csv files.csv
```

```python
from audiokit import audit_dataset, inspect_audio

report = inspect_audio("sample.wav")          # report.duration, .rms_dbfs, .issues, ...
summary = audit_dataset("dataset/", splits={"train": "train.csv", "test": "test.csv"})
print(summary)
summary.to_json("report.json")
```

It finds empty, unreadable, cut-off, silent, clipped, and unusually short or long files, DC
offset, NaN, mixed formats, duplicates, and audio or speakers that are in more than one split.
With `--fail-on corrupted,split_leakage`, the command exits with status 3 if it finds one of
these. [`docs/audit.md`](docs/audit.md) defines every measurement and its limits, and
[`examples/audit`](examples/audit) has example reports. All limits are heuristics: set them for
your data.

## Design notes & deliberate divergences from the seed code

- **No `rich`.** sherox prints status with `rich`; audiokit uses the stdlib
  `logging` module and raises `AudiokitError`, keeping the dependency surface to
  numpy/scipy/soundfile so it imports instantly everywhere.
- **`download_file` progress goes to stderr** and can be silenced with
  `progress=False` (libraries shouldn't pollute stdout).
- **`pipe_stream` accepts an injectable `stream`**, making it unit-testable
  without monkeypatching `sys.stdin`.
- **`energy_vad` returns sample-index `(start, end)` pairs + a mask** instead of
  copying sub-arrays, which is more reusable than the original `segment_cough`.
- **`SNREstimator` drops the matplotlib plotting method** — out of scope for a
  plumbing library; lazy-imports `scipy.signal.windows.hamming` only when used.
- Excluded on purpose: `denoise_gen` (needs `noisereduce`) and any ONNX/torch VAD
  (needs sherpa-onnx/torch). Those belong in the consuming repos.

## Tests

```bash
uv run --with pytest pytest -q       # all offline & deterministic
```

`tests/` (all self-contained — no network, no microphone, no external models):

| File | Covers |
|------|--------|
| `test_io.py` | round-trip chunked read, resample-on-read, duration, mono enforcement, `channels` option, `resample`, `pipe_stream` EOF + padding |
| `test_download.py` | fresh HTTP download, resume, truncated and stalled transfers, file or URL changed after an interruption, wrong answers to a `Range` request, bad-URL error, tar traversal filtering, SHA-256 verification |
| `test_download_concurrent.py` | threads and processes that download to the same `dest`, killed process, failed move, file system without locks |
| `test_integrity.py` | manifest creation and integrity verification |
| `test_contract.py` | feature-contract read/write and model-feature-name validation |
| `test_segment.py` | segment CSV read/write and audformat-style index conversion |
| `test_scaler.py` | `NumpyStandardScaler` and scaler JSON export/load |
| `test_testing.py` | shared synthetic audio fixture factories |
| `test_vad.py` | single-burst detection, events at the start and end, empty signal, pure silence, segment/mask consistency |
| `test_cli.py` | mic level bar, `run_cli` messages and exit codes |
| `test_inspection.py` | every measurement against known signals, block-size independence, memory, hashes, empty/unreadable/cut-off files |
| `test_audit.py` | statistics, warnings, duplicates, equal names, splits and manifests, speaker overlap, JSON/CSV/text reports, files stay unchanged |
| `test_main.py` | `audiokit audit`: options, exit codes, output encodings, the example |
| `test_snr.py` | high-SNR positive, silence→0, short-signal guard, event-over-background, no-event→0 |
| `test_package.py` | version string and complete public-API export |

Network/microphone-bound paths (`mic_stream`, live capture) are intentionally not
unit-tested; `download_file` is exercised against a local threaded HTTP server.

## Status & next steps

- [x] Standalone, installable `audiokit` package (src-layout, `uv` + `.venv`).
- [x] Core modules (`io`, `download`, `vad`, `snr`, `cli`) + `errors`.
- [x] Priority 2 shared infrastructure: SHA-256 download verification, integrity manifests, shared synthetic-audio test factories.
- [x] Priority 3 bridge infrastructure: feature contracts, audformat-compatible segment CSV, scaler JSON serialisation/runtime loader.
- [x] Test suite; deterministic and offline.
- [ ] Integrate **coughkit** with audiokit: delegate `segment_cough` / `compute_SNR`
  to `energy_vad` / `compute_snr`, then add feature-contract-aware model loading.
- [x] Integrate **sherox** with audiokit: `audio._resample` and `utils.safe_tar_members`.
- [ ] Let **sherox** use `download_file`, and add model integrity checks.
- [ ] Integrate **nkululeko** with audiokit: reuse `SNREstimator`, add external
  segment CSV ingestion, and use scaler JSON helpers for portable bundles.

Consumers should declare `audiokit` in `[project.dependencies]` and, for local
workspace development, resolve it via `[tool.uv.sources] audiokit = { path =
"../audiokit", editable = true }`. See [`cross_repo_analysis.md`](../cross_repo_analysis.md)
§9 for the full roadmap.
