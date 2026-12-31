"""Measurements of single files, compared with values that are known from the signal."""

import hashlib
import math
import os
import warnings

import numpy as np
import pytest
import soundfile as sf

from audiokit import AuditThresholds, estimate_snr, inspect_audio, inspection, read_wav
from audiokit.testing import make_noise, make_silence, make_sine, write_mono_wav

SR = 16000


def _write(path, signal, sr=SR, subtype="FLOAT"):
    sf.write(str(path), signal, sr, subtype=subtype)
    return path


def _inspect(tmp_path, signal, sr=SR, subtype="FLOAT", **kwargs):
    return inspect_audio(_write(tmp_path / "a.wav", signal, sr, subtype), **kwargs)


def test_clean_sine(tmp_path):
    report = _inspect(tmp_path, make_sine(200.0, 1.5, SR, amplitude=0.5), subtype="PCM_16")
    assert (report.status, report.error, report.issues) == ("ok", "", [])
    assert (report.format, report.subtype) == ("WAV", "PCM_16")
    assert (report.sample_rate, report.channels, report.frames, report.duration) == (SR, 1, 24000, 1.5)
    assert report.peak == pytest.approx(0.5, abs=1e-4)
    assert report.peak_dbfs == pytest.approx(-6.02, abs=0.01)
    assert report.rms == pytest.approx(0.5 / math.sqrt(2), abs=1e-4)
    assert report.rms_dbfs == pytest.approx(-9.03, abs=0.01)
    assert report.dc_offset == pytest.approx(0, abs=1e-4)
    assert (report.clipping_ratio, report.silence_ratio, report.non_finite) == (0, 0, 0)


@pytest.mark.parametrize("sr", [8000, 11025, 22050, 44100, 48000])
def test_sample_rates(tmp_path, sr):
    report = _inspect(tmp_path, make_sine(200.0, 1.0, sr, amplitude=0.5), sr)
    assert (report.sample_rate, report.frames, report.duration) == (sr, sr, 1.0)
    assert report.issues == []


def test_silence(tmp_path):
    report = _inspect(tmp_path, make_silence(1.0, SR))
    assert (report.peak, report.rms, report.silence_ratio) == (0, 0, 1)
    assert (report.peak_dbfs, report.rms_dbfs, report.snr_db) == (None, None, None)
    assert report.issues == ["silent"]


def test_silence_ratio_counts_quiet_frames(tmp_path):
    signal = np.concatenate([make_sine(200.0, 0.4, SR), make_sine(200.0, 0.6, SR, amplitude=1e-4)])
    assert _inspect(tmp_path, signal).silence_ratio == pytest.approx(0.6)
    loose = AuditThresholds(silence_dbfs=-90.0)
    assert _inspect(tmp_path, signal, thresholds=loose).silence_ratio == 0


def test_last_short_frame_counts_by_its_length(tmp_path):
    signal = np.concatenate([make_sine(200.0, 0.02, SR), np.zeros(80, np.float32)])  # 320 + 80 samples
    assert _inspect(tmp_path, signal).silence_ratio == pytest.approx(80 / 400)


def test_silence_in_all_channels(tmp_path):
    left = np.append(make_sine(200.0, 0.5, SR), np.zeros(SR // 2, np.float32))
    assert _inspect(tmp_path, np.stack([left, left], axis=1)).silence_ratio == 0.5
    for channels in (2, 6):
        report = _inspect(tmp_path, np.zeros((SR, channels)))
        assert (report.silence_ratio, report.issues) == (1, ["silent"])
        for level, ratio in ((-61, 1), (-59, 0)):                            # a sine has 3 dB less than its peak
            tone = make_sine(200.0, 1.0, SR, 10 ** ((level + 3.01) / 20), dtype=np.float64)
            assert _inspect(tmp_path, np.stack([tone] * channels, axis=1)).silence_ratio == ratio


def test_muted_input_with_an_offset_is_silent(tmp_path):
    noise = make_noise(1.0, SR, 1e-4)
    assert _inspect(tmp_path, noise + 0.005).issues == ["silent"]
    assert _inspect(tmp_path, np.stack([noise + 0.005, noise - 0.005], axis=1)).issues == ["silent"]


def test_clipping_ratio_is_the_part_of_flat_peaks(tmp_path):
    signal = np.clip(make_sine(200.0, 1.0, SR, amplitude=2.0, dtype=np.float64), -1, 1)
    expected = np.count_nonzero(np.abs(signal) == 1) / len(signal)          # about 2/3
    for subtype in ("PCM_16", "PCM_24", "FLOAT", "PCM_U8", "ULAW", "ALAW"):
        report = _inspect(tmp_path, signal, subtype=subtype)
        assert report.clipping_ratio == pytest.approx(expected, abs=0.03), subtype
        assert "clipping" in report.issues


def test_clean_peak_at_full_scale_is_not_clipping(tmp_path):
    report = _inspect(tmp_path, make_sine(200.0, 1.0, SR, amplitude=1.0), subtype="PCM_16")
    assert report.peak > 0.9999
    assert (report.clipping_ratio, report.issues) == (0, [])


def test_clipped_runs_need_three_samples(tmp_path):
    signal = np.zeros(100, np.float32)
    signal[10:12] = 1.0                                                      # 2 samples: ignored
    signal[20:23] = -1.0
    signal[30], signal[31], signal[32] = 1.0, -1.0, 1.0
    assert _inspect(tmp_path, signal).clipping_ratio == pytest.approx(6 / 100)


def test_clipped_run_at_the_end(tmp_path):
    for length, ratio in ((2, 0), (10, 0.01)):
        signal = np.zeros(1000)
        signal[-length:] = 1
        assert _inspect(tmp_path, signal).clipping_ratio == ratio


def test_dc_offset_of_the_worst_channel(tmp_path):
    left, right = make_sine(200.0, 1.0, SR, 0.3) + 0.05, make_sine(200.0, 1.0, SR, 0.3) - 0.1
    report = _inspect(tmp_path, np.stack([left, right], axis=1))
    assert report.dc_offset == pytest.approx(-0.1, abs=1e-6)                 # not the average
    assert report.issues == ["dc_offset"]


def test_stereo_uses_all_channels(tmp_path):
    left = make_sine(200.0, 1.0, SR, amplitude=0.8)
    report = _inspect(tmp_path, np.stack([left, np.zeros_like(left)], axis=1))
    assert (report.channels, report.frames, report.duration) == (2, SR, 1.0)
    assert report.peak == pytest.approx(0.8, abs=1e-6)
    assert report.rms == pytest.approx(0.8 / 2, abs=1e-6)                    # mean over both channels
    assert report.silence_ratio == 0


def test_snr_is_that_of_estimate_snr(tmp_path):
    signal = make_noise(3.0, SR, 0.001) + np.concatenate([make_sine(300.0, 1.5, SR, 0.5), make_silence(1.5, SR)])
    path = write_mono_wav(tmp_path / "a.wav", signal, SR)
    whole = np.concatenate(list(read_wav(path)))
    assert inspect_audio(path).snr_db == pytest.approx(estimate_snr(whole, SR), abs=1e-9)
    assert inspect_audio(path).snr_db > 30


def test_low_snr_is_an_opt_in_warning(tmp_path):
    noise = make_noise(1.0, SR, 0.1)
    assert _inspect(tmp_path, noise).issues == []
    assert _inspect(tmp_path, noise, thresholds=AuditThresholds(min_snr_db=10)).issues == ["low_snr"]


def test_non_finite_samples_are_counted_and_left_out(tmp_path):
    signal = make_sine(200.0, 1.0, SR, amplitude=0.5)
    signal[[10, 20, 30]] = np.nan, np.inf, -np.inf
    report = _inspect(tmp_path, signal)
    assert (report.non_finite, report.issues) == (3, ["non_finite"])
    assert report.peak == pytest.approx(0.5, abs=1e-6)
    assert report.rms == pytest.approx(0.5 / math.sqrt(2), abs=1e-4)


def test_averages_are_over_finite_samples(tmp_path):
    signal = np.full(1000, 0.5, np.float32)
    signal[::2] = np.nan
    report = _inspect(tmp_path, signal)
    assert (report.rms, report.dc_offset) == (0.5, 0.5)


def test_channels_that_cancel_out_have_no_snr(tmp_path):
    left = make_sine(200.0, 1.0, SR, 0.5)
    assert _inspect(tmp_path, np.stack([left, -left], axis=1)).snr_db is None


def test_only_non_finite_samples(tmp_path):
    report = _inspect(tmp_path, np.full(1000, np.nan, np.float32))
    assert report.non_finite == 1000
    assert (report.peak, report.rms, report.dc_offset, report.snr_db) == (None,) * 4


def test_huge_float_values_do_not_give_infinity(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = _inspect(tmp_path, np.full(1000, 1e200), subtype="DOUBLE")
    assert (report.peak, report.rms) == (1e200, None)


@pytest.mark.parametrize("block", [1, 400, 4096])
def test_result_does_not_depend_on_the_block_size(tmp_path, monkeypatch, block):
    rng = np.random.default_rng(0)
    signal = np.clip(rng.standard_normal((20_011, 2)) * [0.9, 0.1], -1, 1)
    signal[5000:6000], signal[7000:7100, 0], signal[-5:] = 0, 1, 1
    path = _write(tmp_path / "a.wav", signal)
    expected = inspect_audio(path, pcm_hash=True).to_dict()                  # one block
    monkeypatch.setattr(inspection, "_BLOCK_SAMPLES", block)
    result = inspect_audio(path, pcm_hash=True).to_dict()
    assert expected["clipping_ratio"] > 0 and expected["silence_ratio"] > 0
    assert result == {k: pytest.approx(v, rel=1e-8) if isinstance(v, float) else v for k, v in expected.items()}


def test_memory_does_not_grow_with_the_recording(tmp_path):
    tracemalloc = pytest.importorskip("tracemalloc")
    path = _write(tmp_path / "long.wav", np.tile(make_noise(10.0, SR, dtype=np.float32), 60), subtype="PCM_16")
    inspect_audio(path)                                                      # imports
    tracemalloc.start()
    try:
        assert inspect_audio(path, pcm_hash=True).duration == 600
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 15e6                                                       # 77 MB as float64


def test_hashes(tmp_path):
    samples = (make_sine(200.0, 1.0, SR, 0.5) * 32767).astype(np.int16)
    files = {
        "a.wav": (samples, "PCM_16"), "a.flac": (samples, "PCM_16"),
        "a24.wav": (samples.astype(np.int32) << 16, "PCM_24"), "af.wav": (samples / 32768, "FLOAT"),
    }
    reports = [
        inspect_audio(_write(tmp_path / name, data, subtype=subtype), pcm_hash=True)
        for name, (data, subtype) in files.items()
    ]
    assert len({r.sha256 for r in reports}) == 4
    assert len({r.pcm_sha256 for r in reports}) == 1
    assert reports[0].sha256 == hashlib.sha256((tmp_path / "a.wav").read_bytes()).hexdigest()
    other_rate = inspect_audio(_write(tmp_path / "b.wav", samples, 8000, "PCM_16"), pcm_hash=True)
    assert other_rate.pcm_sha256 != reports[0].pcm_sha256
    assert inspect_audio(tmp_path / "a.wav").pcm_sha256 is None


def _status(path):
    report = inspect_audio(path)
    assert report.issues == ([] if report.status == "ok" else [report.status])
    assert (report.frames is None) == (report.status != "ok")
    return report.status, report.error


def test_empty_files(tmp_path):
    (tmp_path / "zero.wav").touch()
    assert _status(tmp_path / "zero.wav") == ("empty", "The file has 0 bytes")
    assert _status(_write(tmp_path / "none.wav", np.zeros(0))) == ("empty", "The file has no samples")


def test_unreadable_files(tmp_path):
    (tmp_path / "text.wav").write_text("This is not audio. " * 20)
    (tmp_path / "samples.raw").write_bytes(bytes(1000))
    assert _status(tmp_path / "text.wav")[0] == "unreadable"
    assert _status(tmp_path / "samples.raw") == ("unreadable", "Raw audio without a header")
    assert _status(tmp_path / "missing.wav") == ("unreadable", "No such file or directory")
    assert _status(tmp_path)[0] == "unreadable"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_named_pipe_does_not_block(tmp_path):
    os.mkfifo(tmp_path / "pipe.wav")
    assert _status(tmp_path / "pipe.wav") == ("unreadable", "Not a regular file")


needs_mp3 = pytest.mark.skipif(not sf.check_format("MP3"), reason="libsndfile without MP3")


@pytest.mark.parametrize("name, format", [
    ("a.wav", "WAV"), ("a.wav", "RF64"), ("a.w64", "W64"), ("a.aiff", "AIFF"), ("a.au", "AU"), ("a.flac", "FLAC"),
    ("a.sph", "NIST"), pytest.param("a.mp3", "MP3", marks=needs_mp3),
])
def test_file_that_was_cut_off_is_corrupted(tmp_path, name, format):
    path = tmp_path / name
    sf.write(str(path), make_noise(3.0, SR, 0.1), SR, format=format)
    assert _status(path) == ("ok", "")
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    assert _status(path)[0] == "corrupted"


def test_damaged_flac_is_corrupted(tmp_path):
    path = _write(tmp_path / "a.flac", make_noise(10.0, SR, 0.1), subtype="PCM_16")
    data = bytearray(path.read_bytes())
    data[-len(data) // 4 : -len(data) // 4 + 5000] = bytes(5000)
    path.write_bytes(data)
    assert _status(path) == ("corrupted", "Decoding fails between samples 65600 and 131200 of 160000")


@needs_mp3
@pytest.mark.parametrize("tag", [b"", b"ID3\x04\0\0" + bytes([0, 0, 2, 0]) + bytes(256)], ids=["plain", "ID3v2"])
def test_mp3_without_a_length_is_not_called_corrupted(tmp_path, tag):
    """libsndfile then estimates the length from the file size, often too long."""
    pytest.importorskip("soundfile", "0.13")                                 # for bitrate_mode
    path = tmp_path / "a.mp3"
    sf.write(str(path), make_noise(3.0, 44100, 0.1), 44100, bitrate_mode="CONSTANT", compression_level=0.5)
    data = path.read_bytes()
    second_frame = data.index(data[:2], 100)                                 # the first one is the Info header
    assert b"Info" in data[:second_frame]
    path.write_bytes(tag + data[second_frame:])
    assert _status(path) == ("ok", "")


@pytest.mark.parametrize("size", [0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0x7FFFF000, 0x7FFFEFFC, 0x7F000008])
def test_unknown_size_in_the_header_is_not_corruption(tmp_path, size):
    """ffmpeg and sox write such a size when they write to a pipe."""
    path = _write(tmp_path / "a.wav", make_sine(200.0, 1.0, SR), subtype="PCM_16")
    data = bytearray(path.read_bytes())
    at = data.index(b"data") + 4
    data[at : at + 4] = size.to_bytes(4, "little")
    path.write_bytes(data)
    assert _status(path) == ("ok", "")
    assert inspect_audio(path).frames == SR


def test_large_file_that_was_cut_off(tmp_path):
    path = _write(tmp_path / "a.wav", make_sine(200.0, 1.0, SR), subtype="PCM_16")
    data = bytearray(path.read_bytes())
    at = data.index(b"data") + 4
    data[at : at + 4] = (3_000_000_000).to_bytes(4, "little")
    path.write_bytes(data)
    assert _status(path) == ("corrupted", f"Cut off: {3_000_000_000 - 2 * SR} bytes are missing")


def test_flac_of_unknown_length_is_not_called_corrupted(tmp_path):
    path = _write(tmp_path / "a.flac", make_sine(200.0, 1.0, SR), subtype="PCM_16")
    data = bytearray(path.read_bytes())
    data[21:26] = bytes([data[21] & 0xF0, 0, 0, 0, 0])                       # total samples in STREAMINFO
    path.write_bytes(data)
    assert _status(path) == ("unreadable", "The header does not say how long the audio is")


def test_duration_limits(tmp_path):
    signal = make_sine(200.0, 1.0, SR, 0.5)
    assert _inspect(tmp_path, signal, thresholds=AuditThresholds(min_duration=1.0, max_duration=1.0)).issues == []
    assert _inspect(tmp_path, signal, thresholds=AuditThresholds(min_duration=1.1)).issues == ["too_short"]
    assert _inspect(tmp_path, signal, thresholds=AuditThresholds(max_duration=0.9)).issues == ["too_long"]


def test_none_turns_warnings_off(tmp_path):
    off = AuditThresholds(
        min_duration=None, max_clipping_ratio=None, max_silence_ratio=None, max_dc_offset=None
    )
    assert _inspect(tmp_path, np.ones(100, np.float32), thresholds=off).issues == []
    assert _inspect(tmp_path, np.zeros(100, np.float32), thresholds=off).issues == []


@pytest.mark.parametrize("wrong", [
    {"clip_level": 0}, {"clip_level": None}, {"clip_level": 1.5}, {"max_silence_ratio": 2}, {"min_duration": -1},
    {"max_dc_offset": math.nan}, {"duration_factor": 0.5}, {"silence_dbfs": -math.inf}, {"max_duration": "10"},
])
def test_wrong_thresholds(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        AuditThresholds(**wrong)


def test_thresholds_can_be_numpy_numbers():
    limits = AuditThresholds(max_duration=np.int64(3), min_snr_db=np.float32(1.5), max_dc_offset=None)
    assert (type(limits.max_duration), limits.max_duration) == (float, 3.0)
    assert (type(limits.min_snr_db), limits.min_snr_db, limits.max_dc_offset) == (float, 1.5, None)
