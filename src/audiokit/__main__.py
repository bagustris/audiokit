"""The ``audiokit`` command, also available as ``python -m audiokit``."""

import argparse
import os
import sys
from typing import List, Optional

from . import __version__
from .audit import ISSUES, audit_dataset
from .cli import run_cli
from .errors import AudiokitError
from .inspection import AuditThresholds

EXIT_QUALITY = 3  # 1 is an error and 2 a wrong command line

_LIMITS = {
    "min_duration": "warn about recordings shorter than this, in seconds",
    "max_duration": "warn about recordings longer than this, in seconds",
    "duration_factor": "warn if a recording is this many times shorter or longer than the median",
    "max_clipping_ratio": "warn if a larger part of the samples is clipped",
    "max_silence_ratio": "warn if a larger part of the recording is silent",
    "max_dc_offset": "warn if the mean is further from zero, relative to full scale",
    "min_snr_db": "warn if the estimated SNR is lower, in dB",
}


def main(argv: Optional[List[str]] = None) -> None:
    """Run the command line *argv* (by default that of the process)."""
    run_cli(lambda: _run(argv))


def _run(argv: Optional[List[str]]) -> None:
    parser = argparse.ArgumentParser(prog="audiokit", description="Purpose-neutral audio tools.")
    parser.add_argument("--version", action="version", version=f"audiokit {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    _audit(_add_audit_parser(commands), parser.parse_args(argv))


def _add_audit_parser(commands) -> argparse.ArgumentParser:  # noqa: ANN001
    parser = commands.add_parser(
        "audit",
        help="check the quality of an audio dataset",
        description="Check an audio dataset for quality problems, duplicates and leakage between "
        "splits. The audio files are never changed.",
        epilog=f"Exit status: 0 done, 1 error, 2 wrong command line, {EXIT_QUALITY} --fail-on found something.",
    )
    parser.add_argument("dataset", help="directory with the audio files")
    parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True,
                        help="include subdirectories (default)")
    parser.add_argument("--output", metavar="JSON", help="write the complete report to this file")
    parser.add_argument("--csv", metavar="CSV", help="write one row per file to this file")
    parser.add_argument("--quiet", action="store_true", help="do not print the summary")
    parser.add_argument("--pcm-hash", action="store_true",
                        help="also find the same samples in different formats, e.g. WAV and FLAC")
    parser.add_argument("--fail-on", metavar="CODE[,CODE...]", type=_codes, default=[],
                        help=f"exit with status {EXIT_QUALITY} on these warnings: any, {', '.join(ISSUES)}")

    splits = parser.add_argument_group("splits", "manifests are .csv, .tsv or .jsonl files")
    for split in ("train", "validation", "test"):
        splits.add_argument(f"--{split}", metavar="MANIFEST", help=f"files of the {split} split")
    splits.add_argument("--path-column", default="file", metavar="NAME",
                        help="column with the audio file (default: %(default)s)")
    splits.add_argument("--speaker-column", metavar="NAME",
                        help="column with the speaker ID (default: speaker, if there is one)")
    splits.add_argument("--speaker-pattern", metavar="REGEX",
                        help="take the speaker ID from the path instead, e.g. '(spk[0-9]+)/'")

    defaults = AuditThresholds()
    limits = parser.add_argument_group("limits", "heuristics; 'none' turns a warning off")
    for name, text in _LIMITS.items():
        limits.add_argument(f"--{name.replace('_', '-')}", type=_number_or_none, metavar="N",
                            default=getattr(defaults, name), help=f"{text} (default: %(default)s)")
    limits.add_argument("--clip-level", type=float, metavar="N", default=defaults.clip_level,
                        help="amplitude that counts as clipped, relative to full scale (default: %(default)s)")
    limits.add_argument("--silence-dbfs", type=float, metavar="DB", default=defaults.silence_dbfs,
                        help="level below which 20 ms count as silent (default: %(default)s)")
    return parser


def _codes(text: str) -> List[str]:
    codes = [code.strip() for code in text.split(",")]
    unknown = [code for code in codes if code not in ISSUES and code != "any"]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown code {', '.join(map(repr, unknown))}")
    return list(ISSUES) if "any" in codes else codes


def _number_or_none(text: str) -> Optional[float]:
    try:
        return None if text.lower() == "none" else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number or 'none': {text!r}") from None


def _audit(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for path in filter(None, (args.output, args.csv)):  # before hours of work
        if os.path.isdir(path):
            raise AudiokitError(f"Can't write the report: {path} is a directory")
    manifests = {split: getattr(args, split) for split in ("train", "validation", "test")}
    try:
        thresholds = AuditThresholds(
            clip_level=args.clip_level,
            silence_dbfs=args.silence_dbfs,
            **{name: getattr(args, name) for name in _LIMITS},
        )
        report = audit_dataset(
            args.dataset,
            recursive=args.recursive,
            thresholds=thresholds,
            pcm_hash=args.pcm_hash,
            splits={split: path for split, path in manifests.items() if path},
            path_column=args.path_column,
            speaker_column=args.speaker_column,
            speaker_pattern=args.speaker_pattern,
            progress=sys.stderr.isatty(),
        )
    except ValueError as exc:  # a threshold or the speaker pattern
        parser.error(str(exc))

    if not args.quiet:
        _print(str(report))
    if args.output:
        report.to_json(args.output)
    if args.csv:
        report.to_csv(args.csv)

    failed = [code for code in args.fail_on if code in report.issues]
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(EXIT_QUALITY)


def _print(text: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"  # may not have all characters of the file names
    print(text.encode(encoding, "backslashreplace").decode(encoding))


if __name__ == "__main__":
    main()
