"""Small CLI helpers shared by the consuming toolkits' command-line tools."""

import shutil
import sys
from typing import Callable

import numpy as np

from .errors import AudiokitError


def render_mic_level(chunk, prefix: str = "  ", suffix: str = "") -> None:
    """Write a live RMS energy bar for ``chunk`` to stdout in place.

    Overwrites the current line with ``\\r``; the caller is responsible for
    clearing or advancing the line before printing other output.
    An optional ``suffix`` (e.g. a running count) is appended after the bar.
    The line is cut or space-padded to one column less than the terminal width,
    so it never wraps and always covers what the previous call wrote.
    """
    energy = float(np.sqrt(np.mean(np.asarray(chunk, dtype=np.float64) ** 2)))
    # ASCII on purpose: "█" is unencodable on some stdouts (cp932, cp1252) and
    # drawn double-width by some CJK terminals.
    bar = "#" * min(int(energy * 500), 40)
    line = f"{prefix}mic: {bar:<40} {energy:.4f}"
    if suffix:
        line += f"  |  {suffix}"
    width = shutil.get_terminal_size().columns - 1
    sys.stdout.write(f"\r{line[:width]:<{width}}")
    sys.stdout.flush()


def run_cli(impl: Callable[[], None]) -> None:
    """Run a CLI entrypoint, mapping library exceptions to exit codes.

    ``AudiokitError`` → message on stderr, exit 1; ``KeyboardInterrupt`` → exit 130.
    """
    try:
        impl()
    except AudiokitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
