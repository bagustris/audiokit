import numpy as np
import pytest

from audiokit import energy_vad


def test_energy_vad_detects_single_burst(burst_signal):
    sig, sr, burst = burst_signal
    segments, mask = energy_vad(sig, sr)

    assert len(segments) == 1
    # the centre of the burst must be marked active
    centre = (burst.start + burst.stop) // 2
    assert mask[centre]
    # the segment brackets the burst (with padding)
    start, end = segments[0]
    assert start <= burst.start
    assert end >= burst.stop


def test_energy_vad_empty_signal():
    segments, mask = energy_vad(np.array([], dtype=np.float32), 16000)
    assert segments == []
    assert mask.shape == (0,)


def test_energy_vad_pure_silence_detects_nothing():
    segments, mask = energy_vad(np.zeros(16000, dtype=np.float32), 16000)
    assert segments == []
    assert not mask.any()


def test_energy_vad_segment_slices_are_consistent(burst_signal):
    sig, sr, _ = burst_signal
    segments, mask = energy_vad(sig, sr)
    # mask True count equals total covered samples across segments
    covered = sum(end - start for start, end in segments)
    assert covered == int(mask.sum())


def test_energy_vad_is_scale_invariant(burst_signal):
    sig, sr, burst = burst_signal
    segments, mask = energy_vad(sig * 0.1, sr)

    assert len(segments) == 1
    centre = (burst.start + burst.stop) // 2
    assert mask[centre]


@pytest.mark.parametrize("dur", np.arange(0.3, 0.8, 0.0123))
def test_energy_vad_keeps_an_event_at_the_end(dur):
    sr = 16000
    burst = np.sin(2 * np.pi * 440 * np.arange(int(dur * sr)) / sr)
    sig = np.concatenate([np.zeros(2 * sr), burst])
    segments, mask = energy_vad(sig, sr)
    assert len(segments) == 1
    start, end = segments[0]
    assert start == pytest.approx(2 * sr - 0.2 * sr, abs=20)
    assert end == len(sig)
    assert mask[start:].all()


def test_energy_vad_same_event_at_start_middle_and_end():
    sr = 16000
    burst = np.sin(2 * np.pi * 440 * np.arange(int(0.3 * sr)) / sr)
    short = burst[: int(0.15 * sr)]                 # shorter than min_len
    rest = np.zeros(2 * sr)
    for event, found in ((burst, 1), (short, 0)):
        for parts in ([event, rest], [rest[:sr], event, rest[:sr]], [rest, event]):
            segments, _ = energy_vad(np.concatenate(parts), sr)
            assert len(segments) == found
