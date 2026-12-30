import io as _io

import numpy as np
import pytest
import soundfile as sf

from audiokit import AudiokitError, read_wav, resample, wav_duration
from audiokit.io import pipe_stream


def test_read_wav_same_rate_reconstructs(mono_wav):
    path, sig, sr = mono_wav
    chunks = list(read_wav(path, target_sr=sr, chunk_size=0.1))
    assert all(c.dtype == np.float32 for c in chunks)
    out = np.concatenate(chunks)
    assert len(out) == len(sig)
    assert np.allclose(out, sig, atol=1e-6)


def test_read_wav_resamples_to_half(mono_wav):
    path, sig, sr = mono_wav
    out = np.concatenate(list(read_wav(path, target_sr=sr // 2, chunk_size=0.1)))
    assert abs(len(out) - len(sig) // 2) <= 2


def test_wav_duration(mono_wav):
    path, sig, sr = mono_wav
    assert wav_duration(path) == pytest.approx(len(sig) / sr, abs=1e-6)


def test_read_wav_rejects_stereo(stereo_wav):
    with pytest.raises(AudiokitError):
        list(read_wav(stereo_wav))


@pytest.mark.parametrize("sr", [16000, 44100])          # streamed, resampled
@pytest.mark.parametrize("channels, amplitude", [("mix", 0.4), ("first", 0.6)])
def test_read_wav_stereo(tmp_path, sr, channels, amplitude):
    tone = np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    path = str(tmp_path / "stereo.wav")
    sf.write(path, np.column_stack([0.6 * tone, 0.2 * tone]), sr, subtype="FLOAT")

    chunks = list(read_wav(path, 16000, chunk_size=0.1, channels=channels))

    assert all(c.dtype == np.float32 and c.ndim == 1 for c in chunks)
    assert [len(c) for c in chunks] == [1600] * 10
    expected = amplitude * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    # The resampler is less exact in the first and last milliseconds.
    assert np.allclose(np.concatenate(chunks)[200:-200], expected[200:-200], atol=1e-3)


@pytest.mark.parametrize("channels", ["mix", "first"])
def test_read_wav_channels_option_leaves_mono_alone(mono_wav, channels):
    path, sig, sr = mono_wav
    assert np.array_equal(np.concatenate(list(read_wav(path, sr, channels=channels))), sig)


def test_read_wav_unknown_channels_option(mono_wav):
    with pytest.raises(ValueError, match="'error', 'mix' or 'first'"):
        list(read_wav(mono_wav[0], channels="left"))


def test_resample_identity_returns_float32(sine_signal):
    sig, sr = sine_signal
    out = resample(sig, sr, sr)
    assert out.dtype == np.float32
    assert np.array_equal(out, sig)


def test_resample_changes_length(sine_signal):
    sig, sr = sine_signal
    out = resample(sig, sr, sr // 2)
    assert abs(len(out) - len(sig) // 2) <= 2


def test_pipe_stream_reads_until_eof():
    sr, chunk_size = 16000, 0.16
    chunk_frames = int(sr * chunk_size)
    samples = np.arange(chunk_frames * 2, dtype=np.int16)
    stream = _io.BytesIO(samples.tobytes())

    chunks = list(pipe_stream(capture_rate=sr, chunk_size=chunk_size, stream=stream))

    assert len(chunks) == 2
    out = np.concatenate(chunks)
    assert np.allclose(out, samples.astype(np.float32) / 32768.0)


def test_pipe_stream_pads_last_partial_chunk():
    sr, chunk_size = 16000, 0.16
    chunk_frames = int(sr * chunk_size)
    samples = np.ones(chunk_frames + 5, dtype=np.int16)  # 1.x chunks
    stream = _io.BytesIO(samples.tobytes())

    chunks = list(pipe_stream(capture_rate=sr, chunk_size=chunk_size, stream=stream))

    assert len(chunks) == 2
    assert all(len(c) == chunk_frames for c in chunks)
    # the trailing pad samples are zeros
    assert chunks[1][5:].sum() == 0
