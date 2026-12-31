"""Make a small synthetic dataset with typical problems and audit it.

    python examples/audit/make_example.py [DIRECTORY]

``summary.txt``, ``report.json`` and ``files.csv`` next to this script are its output.
"""

import csv
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from audiokit.__main__ import main
from audiokit.testing import make_noise, make_silence, make_sine

SR = 16000


def _utterance(pitch: float, seconds: float, sr: int = SR) -> np.ndarray:
    """A tone with pauses over quiet noise, instead of speech."""
    tone = make_sine(pitch, seconds, sr, amplitude=0.4)
    pauses = np.sin(2 * np.pi * np.arange(len(tone)) / sr) > -0.5
    return tone * pauses + make_noise(seconds, sr, amplitude=0.002, seed=int(pitch))


def make_dataset(root: Path) -> None:
    def write(name: str, signal: np.ndarray, sr: int = SR, subtype: str = "PCM_16") -> None:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(root / name), signal, sr, subtype=subtype)

    for speaker, pitch in (("s01", 120.0), ("s02", 180.0), ("s03", 240.0)):
        for number in range(3):
            write(f"{speaker}/{number:03d}.wav", _utterance(pitch + 5 * number, 2.0 + number / 2))
    shutil.copy(root / "s01/001.wav", root / "s02/copy_of_001.wav")
    sf.write(str(root / "s03/002_copy.flac"), sf.read(str(root / "s03/002.wav"), dtype="int16")[0], SR)

    write("problems/clipped.wav", np.clip(5 * _utterance(150.0, 2.0), -1, 1))
    write("problems/dc_offset.wav", _utterance(155.0, 2.0) + 0.1)
    write("problems/silent.wav", make_silence(2.0, SR))
    write("problems/short.wav", _utterance(160.0, 0.05))
    write("problems/long.wav", _utterance(165.0, 30.0))
    write("problems/telephone.wav", _utterance(170.0, 2.0, 8000), 8000, "ULAW")
    write("problems/stereo.wav", np.stack([_utterance(175.0, 2.0), _utterance(185.0, 2.0)], axis=1))
    with_nan = _utterance(190.0, 2.0)
    with_nan[1000:1010] = np.nan
    # Not with soundfile, which puts the time into float files: the hash would always change.
    wavfile.write(root / "problems/nan.wav", SR, with_nan.astype(np.float32))
    write("problems/cut_off.wav", _utterance(195.0, 2.0))
    os.truncate(root / "problems/cut_off.wav", 20_000)
    (root / "problems/empty.wav").touch()
    (root / "problems/not_audio.wav").write_text("404: Not Found\n")

    splits = {
        "train": [("s01/000.wav", "s01"), ("s01/001.wav", "s01"), ("s02/000.wav", "s02"), ("s03/002.wav", "s03")],
        "validation": [("s02/001.wav", "s02")],
        "test": [("s02/copy_of_001.wav", "s04"), ("s03/002_copy.flac", "s03")],
    }
    for split, rows in splits.items():
        with (root / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([("file", "speaker"), *rows])


if __name__ == "__main__":
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "audit-example")
    make_dataset(work / "dataset")
    os.chdir(work)
    main([
        "audit", "dataset", "--recursive", "--pcm-hash",
        "--train", "dataset/train.csv", "--validation", "dataset/validation.csv", "--test", "dataset/test.csv",
        "--output", "report.json", "--csv", "files.csv",
    ])
