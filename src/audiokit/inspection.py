"""Audio file inspection — format, level, and quality measurements of one file.

The file is decoded in blocks, so memory use does not grow with its length
(except for 800 bytes per second of audio for the SNR estimate). The
definitions and limits of all measurements are in ``docs/audit.md``.
"""

import hashlib
import math
import numbers
import os
import re
import stat
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .download import sha256_of
from .io import _require_soundfile
from .snr import SNREstimator

_BLOCK_SAMPLES = 65536  # of all channels together
_FRAME_SECONDS = 0.02  # for silence and SNR
_CLIP_RUN = 3  # samples in a row; a clean peak only touches full scale
# Largest positive value of formats that do not reach 1.0 when they clip.
_FULL_SCALE = {
    "PCM_S8": 127 / 128,
    "PCM_U8": 127 / 128,
    "ULAW": 32124 / 32768,
    "ALAW": 32256 / 32768,
}

# libsndfile reads a file that was cut off without an error, but its log says
# e.g. "data : 64000 (should be 31978)".
_CUT_OFF = re.compile(
    r"^\s*(?:data|SSND|Data Size|riff|Riff size)\s*:\s*(\d+) \(should be (\d+)\)", re.MULTILINE
)
# Programs that write to a pipe can't know the size. They put one of these into the
# header, up to 0x1000 more or less, because it has to fit the sample size.
_PLACEHOLDERS = (0x7F000000, 0x7FFFF000, 0xFFFFF000)
_NIST_SAMPLES = re.compile(rb"^sample_count -i (\d+)", re.MULTILINE)
_MALFORMED_FILE = 3  # libsndfile error code


@dataclass(frozen=True)
class AuditThresholds:
    """How to measure, and when to warn.

    All values are heuristics: choose them for your data. ``None`` turns a warning
    off; ``clip_level`` and ``silence_dbfs`` are needed for the measurements.
    """

    clip_level: float = 0.999  # of full scale
    silence_dbfs: float = -60.0
    min_duration: Optional[float] = 0.1  # seconds
    max_duration: Optional[float] = None
    duration_factor: Optional[float] = 10.0  # shorter or longer than the median of the dataset
    max_clipping_ratio: Optional[float] = 0.001
    max_silence_ratio: Optional[float] = 0.95
    max_dc_offset: Optional[float] = 0.01
    min_snr_db: Optional[float] = None

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None and item.name not in ("clip_level", "silence_dbfs"):
                continue
            if not isinstance(value, numbers.Real) or not math.isfinite(value):
                raise ValueError(f"{item.name} must be a finite number, not {value!r}.")
            object.__setattr__(self, item.name, float(value))  # JSON can't store NumPy numbers
            if item.name not in ("silence_dbfs", "min_snr_db") and value < 0:
                raise ValueError(f"{item.name} must not be negative, got {value}.")
        for name in ("clip_level", "max_clipping_ratio", "max_silence_ratio"):
            if (getattr(self, name) or 0) > 1:
                raise ValueError(f"{name} must be at most 1, got {getattr(self, name)}.")
        if self.clip_level == 0:
            raise ValueError("clip_level must be greater than 0.")
        if self.duration_factor is not None and self.duration_factor < 1:
            raise ValueError(f"duration_factor must be at least 1, got {self.duration_factor}.")


@dataclass
class AudioReport:
    """What ``inspect_audio`` found. Values that could not be measured are ``None``.

    ``status`` is ``"ok"``, ``"empty"`` (no samples), ``"unreadable"`` (can't be
    opened as audio) or ``"corrupted"`` (damaged or cut off; ``error`` says how).
    Only an ``"ok"`` file has measurements. ``splits`` and ``speakers`` are
    filled in by ``audit_dataset``.
    """

    path: str
    status: str = "ok"
    error: str = ""
    format: Optional[str] = None
    subtype: Optional[str] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    frames: Optional[int] = None  # samples per channel
    duration: Optional[float] = None  # seconds
    peak: Optional[float] = None
    rms: Optional[float] = None
    dc_offset: Optional[float] = None
    clipping_ratio: Optional[float] = None
    silence_ratio: Optional[float] = None
    snr_db: Optional[float] = None
    non_finite: Optional[int] = None
    sha256: Optional[str] = None
    pcm_sha256: Optional[str] = None
    splits: List[str] = field(default_factory=list)
    speakers: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)

    @property
    def peak_dbfs(self) -> Optional[float]:
        """Peak in dB relative to full scale, ``None`` for digital silence."""
        return _dbfs(self.peak)

    @property
    def rms_dbfs(self) -> Optional[float]:
        """RMS in dB relative to full scale, ``None`` for digital silence."""
        return _dbfs(self.rms)

    def to_dict(self) -> Dict[str, object]:
        """Return all values for JSON or CSV, with 9 significant digits."""
        result: Dict[str, object] = {}
        for item in fields(self):
            result[item.name] = _rounded(getattr(self, item.name))
            if item.name in ("peak", "rms"):
                result[f"{item.name}_dbfs"] = _rounded(getattr(self, f"{item.name}_dbfs"))
        return result


def inspect_audio(
    path: "Path | str",
    *,
    thresholds: Optional[AuditThresholds] = None,
    pcm_hash: bool = False,
) -> AudioReport:
    """Measure one audio file. It is only read, never changed.

    A file that is missing, empty, unreadable, or corrupted does not raise an
    error: see ``status`` and ``error`` of the returned ``AudioReport``.
    ``issues`` lists the warnings for the given *thresholds*.

    With *pcm_hash*, ``pcm_sha256`` identifies the decoded samples together with
    the sample rate and number of channels. It is the same for lossless copies in
    another container or bit depth, for example WAV and FLAC.
    """
    thresholds = thresholds or AuditThresholds()
    report = AudioReport(path=os.fspath(path))
    try:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode):  # reading a named pipe would never end
            raise OSError("Not a regular file")
        report.sha256 = sha256_of(path)
    except OSError as exc:
        report.status, report.error = "unreadable", exc.strerror or str(exc)
    else:
        if info.st_size == 0:
            report.status, report.error = "empty", "The file has 0 bytes"
        else:
            _decode(path, report, thresholds, pcm_hash)
    report.issues = _issues(report, thresholds)
    return report


def _decode(
    path: "Path | str", report: AudioReport, thresholds: AuditThresholds, pcm_hash: bool
) -> None:
    """Fill in the format and, if all samples can be decoded, the measurements."""
    _sf = _require_soundfile()
    try:
        # As bytes, a name that is not valid UTF-8 works too. Windows needs text.
        f = _sf.SoundFile(os.fspath(path) if os.name == "nt" else os.fsencode(path))
    except TypeError:
        report.status, report.error = "unreadable", "Raw audio without a header"
        return
    except (RuntimeError, ValueError) as exc:
        damaged = getattr(exc, "code", None) == _MALFORMED_FILE
        report.status = "corrupted" if damaged else "unreadable"
        report.error = getattr(exc, "error_string", "") or str(exc)
        return

    with f:
        report.format, report.subtype = f.format, f.subtype
        report.sample_rate, report.channels = f.samplerate, f.channels
        if f.frames >= 2**62:
            report.status, report.error = "unreadable", "The header does not say how long the audio is"
            return
        cut_off = _missing_bytes(f.extra_info)
        if cut_off:
            report.status, report.error = "corrupted", f"Cut off: {cut_off} bytes are missing"
            return
        announced = _NIST_SAMPLES.search(_read_start(path, 1024)) if f.format == "NIST" else None
        if announced and int(announced[1]) > f.frames:  # libsndfile ignores this field
            report.status = "corrupted"
            report.error = f"Cut off: only {f.frames} of {int(announced[1])} samples"
            return

        meter = _Meter(f, thresholds, pcm_hash)
        try:
            while len(block := f.read(meter.block_frames, dtype="float64", always_2d=True)):
                meter.add(block)
        except RuntimeError:
            end = min(meter.frames + meter.block_frames, f.frames)
            report.status = "corrupted"
            report.error = f"Decoding fails between samples {meter.frames} and {end} of {f.frames}"
            return
        if meter.frames < f.frames and not _length_is_estimated(path, f.subtype):
            report.status = "corrupted"
            report.error = f"Only {meter.frames} of {f.frames} samples can be decoded"
        elif meter.frames == 0:
            report.status, report.error = "empty", "The file has no samples"
        else:
            meter.write_to(report)


def _missing_bytes(log: str) -> int:
    for announced, present in _CUT_OFF.findall(log):
        size, missing = int(announced), int(announced) - int(present)
        unknown = size >= 2**62 or any(abs(size - value) <= 0x1000 for value in _PLACEHOLDERS)
        if missing > 1 and not unknown:  # 1 can be the padding
            return missing
    return 0


def _read_start(path: "Path | str", size: int, offset: int = 0) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(size)


def _length_is_estimated(path: "Path | str", subtype: str) -> bool:
    """Whether this is an MP3 without a Xing or Info header, which has the exact length."""
    if subtype != "MPEG_LAYER_III":
        return False
    start = _read_start(path, 10)
    tag = 0
    if start.startswith(b"ID3") and len(start) == 10:  # 4 x 7 bits
        tag = 10 + sum(byte << shift for byte, shift in zip(start[6:], (21, 14, 7, 0)))
    first_frame = _read_start(path, 200, tag)
    return b"Xing" not in first_frame and b"Info" not in first_frame


class _Meter:
    """Adds up all measurements block by block."""

    def __init__(self, f, thresholds: AuditThresholds, pcm_hash: bool) -> None:  # noqa: ANN001
        self.sample_rate, self.channels = f.samplerate, f.channels
        self.frame_length = max(1, round(_FRAME_SECONDS * f.samplerate))
        # A multiple, so that no 20 ms frame is split between two blocks.
        self.block_frames = self.frame_length * math.ceil(
            _BLOCK_SAMPLES / self.channels / self.frame_length
        )
        self.clip_level = thresholds.clip_level * _FULL_SCALE.get(f.subtype, 1.0)
        self.silence_power = 10 ** (thresholds.silence_dbfs / 10)

        self.frames = 0
        self.finite = np.zeros(self.channels, dtype=np.int64)
        self.peak = 0.0
        self.sum = np.zeros(self.channels)
        self.square_sum = 0.0
        self.clipped = 0
        self.clip_run = [0] * self.channels  # samples at the end of the last block
        self.silent = 0  # samples per channel

        self.hop = max(1, self.frame_length // 2)
        self.snr = SNREstimator([], f.samplerate, self.frame_length, self.hop)
        self.snr_rest = np.zeros(0)
        self.log_energies: List[np.ndarray] = []

        self.pcm = None
        if pcm_hash:
            self.pcm = hashlib.sha256(f"{f.samplerate} Hz, {f.channels} channels\n".encode())

    def add(self, block: np.ndarray) -> None:
        if self.pcm is not None:
            # float64 holds every PCM and float format exactly; + 0.0 turns -0.0 into 0.0
            self.pcm.update((block + 0.0).astype("<f8").tobytes())
        self.frames += len(block)
        finite = np.isfinite(block)
        self.finite += np.count_nonzero(finite, axis=0)
        if not finite.all():
            block = np.where(finite, block, 0.0)

        with np.errstate(over="ignore", invalid="ignore"):  # float files can hold any number
            magnitude = np.abs(block)
            self.peak = max(self.peak, float(magnitude.max()))
            self.sum += block.sum(axis=0)
            power = np.square(block).sum(axis=1)
            self.square_sum += float(power.sum())
            self._add_silence(block, power)
            self._add_clipping(magnitude >= self.clip_level)
            self._add_energies(block.mean(axis=1))

    def _add_silence(self, block: np.ndarray, power: np.ndarray) -> None:
        starts = np.arange(0, len(block), self.frame_length)
        lengths = np.diff(starts, append=len(block))
        mean_power = np.add.reduceat(power, starts) / (lengths * self.channels)
        # Without the DC part: a muted input with an offset is silent too.
        means = np.add.reduceat(block, starts, axis=0) / lengths[:, None]
        mean_power -= np.square(means).mean(axis=1)
        self.silent += int(lengths[mean_power < self.silence_power].sum())

    def _add_clipping(self, loud: np.ndarray) -> None:
        for channel in np.flatnonzero(loud.any(axis=0) | (np.array(self.clip_run) > 0)):
            column = np.concatenate(([False], loud[:, channel], [False]))
            edges = np.flatnonzero(column[1:] != column[:-1])
            runs = edges[1::2] - edges[::2]
            if loud[0, channel]:
                runs[0] += self.clip_run[channel]
            else:
                runs = np.append(runs, self.clip_run[channel])
                if loud[-1, channel]:  # keep the run at the end of the block last
                    runs[-2], runs[-1] = runs[-1], runs[-2]
            self.clip_run[channel] = 0
            if loud[-1, channel]:  # may go on in the next block
                self.clip_run[channel], runs = int(runs[-1]), runs[:-1]
            self.clipped += int(runs[runs >= _CLIP_RUN].sum())

    def _add_energies(self, mono: np.ndarray) -> None:
        """The same frame energies as ``SNREstimator``, without a loop over the frames."""
        from scipy.signal.windows import hamming  # noqa: PLC0415

        signal = np.concatenate((self.snr_rest, mono))
        count = max(0, 1 + (len(signal) - self.frame_length) // self.hop)
        self.snr_rest = signal[count * self.hop :].copy()
        if count:
            frames = np.lib.stride_tricks.sliding_window_view(signal, self.frame_length)[:: self.hop]
            energies = np.square(frames * hamming(self.frame_length)).sum(axis=1)
            self.log_energies.append(np.log(np.maximum(energies, SNREstimator._ENERGY_FLOOR)))

    def write_to(self, report: AudioReport) -> None:
        samples = self.frames * self.channels
        finite = int(self.finite.sum())
        report.frames = self.frames
        report.duration = self.frames / self.sample_rate
        report.non_finite = samples - finite
        report.silence_ratio = self.silent / self.frames
        clipped = self.clipped + sum(run for run in self.clip_run if run >= _CLIP_RUN)
        report.clipping_ratio = clipped / samples
        if self.pcm is not None:
            report.pcm_sha256 = self.pcm.hexdigest()
        if finite == 0:
            return
        report.peak = self.peak
        report.rms = _finite(math.sqrt(self.square_sum / finite))
        means = self.sum / np.maximum(self.finite, 1)
        report.dc_offset = _finite(means[np.argmax(np.abs(means))])
        if self.log_energies:
            energies = np.concatenate(self.log_energies)
            silent = energies.max() <= math.log(SNREstimator._ENERGY_FLOOR)
            if np.isfinite(energies).all() and not silent:
                report.snr_db = self.snr._compare_quartiles(energies)[0]


def _issues(report: AudioReport, limits: AuditThresholds) -> List[str]:
    """Return the codes of all warnings that need no other file."""
    if report.status != "ok":
        return [report.status]

    def above(value: Optional[float], limit: Optional[float]) -> bool:
        return value is not None and limit is not None and value > limit

    silent = report.silence_ratio == 1 and limits.max_silence_ratio is not None
    found = {
        "non_finite": report.non_finite > 0,
        "too_short": above(limits.min_duration, report.duration),
        "too_long": above(report.duration, limits.max_duration),
        "silent": silent or above(report.silence_ratio, limits.max_silence_ratio),
        "clipping": above(report.clipping_ratio, limits.max_clipping_ratio),
        "dc_offset": report.dc_offset is not None and above(abs(report.dc_offset), limits.max_dc_offset),
        "low_snr": above(limits.min_snr_db, report.snr_db),
    }
    return [code for code, is_found in found.items() if is_found]


def _dbfs(amplitude: Optional[float]) -> Optional[float]:
    return 20 * math.log10(amplitude) if amplitude else None


def _finite(value: float) -> Optional[float]:
    return float(value) if math.isfinite(value) else None


def _rounded(value: object) -> object:
    return float(f"{value:.9g}") if isinstance(value, float) else value


__all__ = [
    "AudioReport",
    "AuditThresholds",
    "inspect_audio",
]
