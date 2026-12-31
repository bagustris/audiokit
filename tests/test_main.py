"""The ``audiokit`` command."""

import csv
import io
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import audiokit
from audiokit.__main__ import main
from audiokit.testing import make_sine, write_mono_wav

SR = 16000


@pytest.fixture
def data(tmp_path):
    """Two directories with one good file each, and one clipped file."""
    root = tmp_path / "data"
    write_mono_wav(root / "a.wav", make_sine(200.0, 1.0, SR, 0.5), SR)
    write_mono_wav(root / "sub" / "b.wav", make_sine(300.0, 1.0, SR, 0.5), SR)
    write_mono_wav(root / "sub" / "c.wav", np.clip(make_sine(400.0, 1.0, SR, 3.0), -1, 1), SR)
    return root


def _exit_code(*args):
    with pytest.raises(SystemExit) as exc:
        main([str(arg) for arg in args])
    return exc.value.code


def test_audit_prints_a_summary_and_writes_reports(data, tmp_path, capsys):
    output, table = tmp_path / "report.json", tmp_path / "files.csv"
    main(["audit", str(data), "--recursive", "--output", str(output), "--csv", str(table)])
    out, err = capsys.readouterr()
    assert "files         3 (3 ok)" in out and "clipping             1  clipped samples: sub/c.wav" in out
    assert err == ""
    assert json.loads(output.read_text(encoding="utf-8"))["issues"] == {"clipping": ["sub/c.wav"]}
    with table.open(newline="", encoding="utf-8") as f:
        assert [row["path"] for row in csv.DictReader(f)] == ["a.wav", "sub/b.wav", "sub/c.wav"]


def test_quiet_and_no_recursive(data, capsys):
    main(["audit", str(data), "--quiet"])
    assert capsys.readouterr() == ("", "")
    main(["audit", str(data), "--no-recursive"])
    assert "files         1 (1 ok)" in capsys.readouterr().out


@pytest.mark.parametrize("codes, failed", [
    ("clipping", "clipping"), ("silent,clipping", "clipping"), ("any", "clipping"), ("silent, corrupted", None),
])
def test_fail_on(data, tmp_path, capsys, codes, failed):
    args = ["audit", str(data), "--output", str(tmp_path / "r.json"), "--fail-on", codes]
    if failed:
        assert _exit_code(*args) == 3
        assert capsys.readouterr().err == f"failed: {failed}\n"
    else:
        main(args)
    assert (tmp_path / "r.json").exists()                                    # also if it fails


def test_limits(data):
    main(["audit", str(data), "--quiet", "--max-clipping-ratio", "none", "--fail-on", "any"])
    assert _exit_code("audit", data, "--quiet", "--min-duration", "1.5", "--fail-on", "too_short") == 3
    assert _exit_code("audit", data, "--quiet", "--min-snr-db", "90", "--fail-on", "low_snr") == 3


def test_splits(data, tmp_path, capsys):
    (tmp_path / "train.csv").write_text("path,who\na.wav,x\n")
    (tmp_path / "test.csv").write_text("path,who\nsub/b.wav,x\n")
    args = ["audit", data, "--train", tmp_path / "train.csv", "--test", tmp_path / "test.csv", "--path-column", "path"]
    main([*map(str, args), "--fail-on", "split_leakage"])
    assert "speaker overlap: not checked" in capsys.readouterr().out
    assert _exit_code(*args, "--speaker-column", "who", "--fail-on", "split_leakage,speaker_overlap") == 3
    assert "x - train: a.wav; test: sub/b.wav" in capsys.readouterr().out


@pytest.mark.parametrize("code", ["low_snr", "split_leakage", "speaker_overlap"])
def test_fail_on_something_that_was_not_checked(data, tmp_path, capsys, code):
    """It must not look like a pass."""
    args = ["audit", data, "--quiet", "--output", tmp_path / "r.json", "--fail-on"]
    assert _exit_code(*args, code) == 1
    assert f"error: --fail-on {code} was not checked: it needs" in capsys.readouterr().err
    assert (tmp_path / "r.json").exists()
    assert _exit_code(*args, "any") == 3                                     # any = all that were checked


def test_fail_on_speaker_overlap_needs_speakers_in_every_split(data, tmp_path, capsys):
    args = ["audit", data, "--fail-on", "speaker_overlap"]
    for split, name, column in (
        ("train", "a.wav", "speaker"), ("validation", "sub/b.wav", "speaker"), ("test", "sub/c.wav", "spk"),
    ):
        (tmp_path / f"{split}.csv").write_text(f"file,{column}\n{name},{split}\n")
        args += [f"--{split}", tmp_path / f"{split}.csv"]
    assert _exit_code(*args) == 1
    out, err = capsys.readouterr()
    assert "speaker IDs in every split" in err
    assert "test          1 files, 0:00:01.0, 0 speakers, 1 files without speaker ID" in out
    (tmp_path / "test.csv").write_text("file,speaker\nsub/c.wav,test\n")
    main([str(arg) for arg in args])


def test_closed_output_streams(data, tmp_path, monkeypatch):
    """Python sets them to None, e.g. for ``audiokit audit ... >&-``."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    main(["audit", str(data), "--output", str(tmp_path / "r.json")])
    assert (tmp_path / "r.json").exists()


def test_reports_are_written_before_printing(data, tmp_path, monkeypatch):
    monkeypatch.setattr("audiokit.__main__._print", lambda text: sys.exit("closed pipe"))
    assert _exit_code("audit", data, "--output", tmp_path / "r.json", "--csv", tmp_path / "f.csv") == "closed pipe"
    assert (tmp_path / "r.json").exists() and (tmp_path / "f.csv").exists()


@pytest.mark.parametrize("args, message", [
    (["--output", "x", "--csv", "./x"], "are the same file"),
    (["--fail-on", "noise"], "unknown code 'noise'"),
    (["--max-silence-ratio", "2"], "max_silence_ratio must be at most 1"),
    (["--min-duration", "x"], "not a number or 'none': 'x'"),
    (["--speaker-pattern", "spk"], "needs a group"),
])
def test_wrong_command_line(data, capsys, args, message):
    assert _exit_code("audit", data, *args) == 2
    assert message in capsys.readouterr().err


def test_errors(data, tmp_path, capsys):
    assert _exit_code("audit", tmp_path / "missing") == 1
    assert capsys.readouterr() == ("", f"error: Not a directory: {tmp_path / 'missing'}\n")
    assert _exit_code("audit", data, "--output", tmp_path) == 1
    assert "is a directory" in capsys.readouterr().err


@pytest.mark.parametrize("encoding", ["ascii", "cp932", "utf-8"])
def test_summary_is_printable_with_any_encoding(data, monkeypatch, encoding):
    write_mono_wav(data / "é日本.wav", np.zeros(SR), SR)
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding))
    main(["audit", str(data)])
    sys.stdout.flush()
    assert b"(almost) only silence" in raw.getvalue()


def test_python_m_audiokit(data):
    result = subprocess.run(
        [sys.executable, "-m", "audiokit", "audit", str(data), "--fail-on", "clipping"],
        env={**os.environ, "PYTHONPATH": str(Path(audiokit.__file__).parents[1])}, capture_output=True, text=True,
    )
    assert (result.returncode, result.stderr) == (3, "failed: clipping\n")


def test_example_reports_are_up_to_date(tmp_path, monkeypatch):
    example = Path(__file__).parents[1] / "examples" / "audit"
    monkeypatch.setattr(sys, "argv", ["make_example.py", str(tmp_path)])
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(example / "make_example.py"), run_name="__main__")
    new, committed = (
        json.loads((folder / "report.json").read_text(encoding="utf-8")) for folder in (tmp_path, example)
    )
    assert new.keys() == committed.keys()
    assert new["issues"] == committed["issues"]                              # the hashes depend on libsndfile
    for key in ("identical_audio", "speaker_overlap"):
        assert [e["splits"] for e in new["leakage"][key]] == [e["splits"] for e in committed["leakage"][key]]
