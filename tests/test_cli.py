"""Tests for the CLI helpers."""

import io
import sys

import numpy as np
import pytest

from audiokit import AudiokitError, render_mic_level, run_cli

LOUD = np.ones(10) * 0.05  # RMS 0.05 -> 25 bar characters


@pytest.fixture
def columns(monkeypatch):
    """Set the terminal width seen by ``shutil.get_terminal_size``."""

    def _set(n: int) -> None:
        monkeypatch.setenv("COLUMNS", str(n))

    _set(80)
    return _set


def _screen(output: str) -> str:
    """Return the row a terminal shows after a series of ``\\r`` overwrites."""
    row: list[str] = []
    for text in output.split("\r"):
        row[: len(text)] = text
    return "".join(row).rstrip()


def test_bar_scales_with_level_and_is_capped(columns, capsys):
    render_mic_level(LOUD)
    assert _screen(capsys.readouterr().out) == f"  mic: {'#' * 25:<40} 0.0500"
    render_mic_level(np.ones(10))
    assert _screen(capsys.readouterr().out) == f"  mic: {'#' * 40} 1.0000"


@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "cp932", "utf-8"])
def test_bar_is_writable_on_any_stdout_encoding(columns, monkeypatch, encoding):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding))
    render_mic_level(LOUD)
    assert b"#" * 25 in raw.getvalue()


@pytest.mark.parametrize("second", ["x", ""])
def test_shorter_suffix_leaves_no_stale_text(columns, capsys, second):
    render_mic_level(LOUD, suffix=second)
    expected = _screen(capsys.readouterr().out)

    render_mic_level(LOUD, suffix="events: 10")
    render_mic_level(LOUD, suffix=second)
    assert _screen(capsys.readouterr().out) == expected


@pytest.mark.parametrize("cols", [40, 80, 200])
def test_line_stays_within_terminal_width(columns, capsys, cols):
    columns(cols)
    render_mic_level(LOUD, suffix="coughs: 12  elapsed: 00:01:30")
    out = capsys.readouterr().out
    assert out.startswith("\r")
    assert len(out) - 1 == cols - 1


def test_run_cli_prints_the_error(capsys):
    def impl():
        raise AudiokitError("Audio must be mono")

    with pytest.raises(SystemExit) as exc:
        run_cli(impl)
    assert exc.value.code == 1
    out, err = capsys.readouterr()
    assert (out, err) == ("", "error: Audio must be mono\n")


def test_run_cli_ctrl_c(capsys):
    def impl():
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exc:
        run_cli(impl)
    assert exc.value.code == 130
    assert capsys.readouterr() == ("", "")
