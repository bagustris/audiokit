"""Dataset audit — quality warnings, duplicates, and leakage between splits.

``audit_dataset`` runs ``inspect_audio`` on every audio file of a directory and
compares the files with each other. It only reads the dataset. The definitions
and limits of all checks are in ``docs/audit.md``.
"""

import csv
import io
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

import numpy as np

from .errors import AudiokitError
from .inspection import AudioReport, AuditThresholds, _rounded, inspect_audio

AUDIO_EXTENSIONS = (
    ".aif", ".aifc", ".aiff", ".au", ".caf", ".flac", ".mp3", ".oga", ".ogg",
    ".opus", ".rf64", ".snd", ".sph", ".w64", ".wav",
)

#: All warning codes, in the order of the report.
ISSUES = {
    "unreadable": "missing, or can't be opened as audio",
    "corrupted": "damaged or cut off",
    "empty": "no samples",
    "non_finite": "NaN or infinite samples",
    "silent": "(almost) only silence",
    "clipping": "clipped samples",
    "dc_offset": "mean far from zero",
    "low_snr": "low estimated SNR",
    "too_short": "unusually short",
    "too_long": "unusually long",
    "format_mismatch": "not the most common sample rate, channels, format and subtype",
    "duplicate": "same audio as another file",
    "split_leakage": "same audio in several splits",
    "speaker_overlap": "speaker in several splits",
}

_PERCENTILES = (5, 25, 50, 75, 95)
_EXAMPLES = 3  # file names per line in the text summary


@dataclass
class DatasetReport:
    """Result of ``audit_dataset``. ``str(report)`` is a summary for the terminal.

    ``files`` has one ``AudioReport`` per file, sorted by name. ``leakage`` is
    ``None`` without splits.
    """

    root: str
    thresholds: AuditThresholds
    files: List[AudioReport]
    pcm_hash: bool = False  # whether duplicates in other formats were searched
    skipped_files: Dict[str, int] = field(default_factory=dict)  # per extension
    skipped_links: List[str] = field(default_factory=list)  # links to directories
    duplicates: List[dict] = field(default_factory=list)
    same_names: List[dict] = field(default_factory=list)
    leakage: Optional[dict] = None
    _inputs: Set[str] = field(default_factory=set, repr=False)  # paths of the audio files and manifests

    @property
    def issues(self) -> Dict[str, List[str]]:
        """Return the names of the files with each warning, without empty entries."""
        found = {code: [f.path for f in self.files if code in f.issues] for code in ISSUES}
        return {code: names for code, names in found.items() if names}

    def summary(self) -> dict:
        """Return totals and distributions. Only files with status ``"ok"`` are measured."""
        good = [f for f in self.files if f.status == "ok"]
        durations = [f.duration for f in good]
        formats = Counter(_format_of(f) for f in good)
        return {
            "files": len(self.files),
            "status": _count(f.status for f in self.files),
            "skipped_files": self.skipped_files,
            "skipped_links": self.skipped_links,
            "total_duration": math.fsum(durations),
            "duration": _distribution(durations),
            "sample_rates": _count(f.sample_rate for f in good),
            "channels": _count(f.channels for f in good),
            "formats": [
                dict(zip(("sample_rate", "channels", "format", "subtype"), key), files=count)
                for key, count in sorted(formats.items(), key=lambda item: (-item[1], item[0]))
            ],
            "issues": {code: len(names) for code, names in self.issues.items()},
        }

    def to_dict(self) -> dict:
        from . import __version__  # noqa: PLC0415 - the package is not complete at import time

        return {
            "schema_version": 1,
            "audiokit_version": __version__,
            "root": self.root,
            "thresholds": asdict(self.thresholds),
            "pcm_hash": self.pcm_hash,
            "summary": _round_all(self.summary()),
            "issues": self.issues,
            "duplicates": self.duplicates,
            "same_names": self.same_names,
            "leakage": _round_all(self.leakage),
            "files": [f.to_dict() for f in self.files],
        }

    def to_json(self, path: "Path | str") -> None:
        """Write the complete report."""
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
        self._write(path, text + "\n")

    def to_csv(self, path: "Path | str") -> None:
        """Write one row per file. Lists are joined with ``;``."""
        table = io.StringIO()
        writer = csv.DictWriter(table, fieldnames=list(AudioReport("").to_dict()), lineterminator="\n")
        writer.writeheader()
        for report in self.files:
            row = report.to_dict()
            writer.writerow({k: ";".join(v) if isinstance(v, list) else v for k, v in row.items()})
        self._write(path, table.getvalue())

    def _write(self, path: "Path | str", text: str) -> None:
        """Write a report, but never in place of an input."""
        if os.path.realpath(path) in self._inputs or self._is_hard_link_to_input(path):
            raise AudiokitError(f"The report would overwrite an audio file or manifest: {path}")
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            # A file name that is not valid UTF-8 is written as \udcXX, which JSON can read.
            with open(path, "w", encoding="utf-8", errors="backslashreplace", newline="") as f:
                f.write(text)
        except OSError as exc:
            raise AudiokitError(f"Can't write the report: {exc}") from exc

    def _is_hard_link_to_input(self, path: "Path | str") -> bool:
        if not os.path.exists(path) or os.stat(path).st_nlink < 2:
            return False
        return any(os.path.exists(name) and os.path.samefile(path, name) for name in self._inputs)

    def __str__(self) -> str:
        return "\n".join(_text_lines(self))


def audit_dataset(
    root: "Path | str",
    *,
    recursive: bool = True,
    thresholds: Optional[AuditThresholds] = None,
    pcm_hash: bool = False,
    splits: "Optional[Mapping[str, Path | str]]" = None,
    path_column: str = "file",
    speaker_column: Optional[str] = None,
    speaker_pattern: Optional[str] = None,
    extensions: Iterable[str] = AUDIO_EXTENSIONS,
    progress: bool = False,
) -> DatasetReport:
    """Inspect all audio files in *root* and compare them with each other.

    Finds files by their *extensions*. Hidden files and directories are left
    out. Links to directories are not followed, but listed in ``skipped_links``.

    Files with the same SHA-256 are duplicates. With *pcm_hash*, so are files
    with the same samples in different containers, such as WAV and FLAC.

    *splits* maps names such as ``"train"`` to manifests: ``.csv`` or ``.tsv``
    files with a header, or ``.jsonl`` files. *path_column* holds the path of the
    audio file, absolute or relative to *root* or to the manifest. The splits are
    then checked for identical audio and for common speakers. Speaker IDs come
    from *speaker_column* (by default ``"speaker"``, if there is one). For files
    without an ID there, you can give a *speaker_pattern*, a regular expression
    whose first group, or group ``speaker``, is the ID in the path. Otherwise,
    file names are never used.

    With *progress*, a counter is written to stderr.

    Raises ``AudiokitError`` if *root* or a manifest can't be read, if there are
    no audio files, or if none of the files of a manifest exists. Bad audio files
    are part of the report instead.
    """
    thresholds = thresholds or AuditThresholds()
    pattern = _speaker_regex(speaker_pattern)
    base = os.path.realpath(root)
    if not os.path.isdir(base):
        raise AudiokitError(f"Not a directory: {root}")

    names, others, links = _find_files(base, recursive, extensions)
    members: Dict[str, List[Tuple[str, str]]] = {}
    for split, manifest in (splits or {}).items():
        members[split] = _read_split(Path(manifest), base, path_column, speaker_column, pattern)
        names.update(name for name, _ in members[split])
    skipped = _count(os.path.splitext(name)[1].lower() for name in others - names)
    if not names:
        hint = f" (skipped: {_skipped_text(skipped, links)})" if skipped or links else ""
        raise AudiokitError(f"No audio files found in {root}{hint}")

    files = []
    for number, name in enumerate(sorted(names), start=1):
        report = inspect_audio(os.path.join(base, name), thresholds=thresholds, pcm_hash=pcm_hash)
        report.path = name
        files.append(report)
        if progress:
            sys.stderr.write(f"\r  {number}/{len(names)} files")
            sys.stderr.flush()
    if progress:
        sys.stderr.write("\n")

    _flag_durations(files, thresholds.duration_factor)
    _flag_formats(files)
    result = DatasetReport(
        root=os.fspath(root),
        thresholds=thresholds,
        files=files,
        pcm_hash=pcm_hash,
        skipped_files=skipped,
        skipped_links=links,
        duplicates=_find_duplicates(files),
        same_names=_find_same_names(files),
        leakage=_find_leakage(files, members, splits) if splits else None,
        _inputs={
            os.path.realpath(path)
            for path in [*(os.path.join(base, name) for name in names), *(splits or {}).values()]
        },
    )
    for report in files:
        report.issues.sort(key=list(ISSUES).index)
    return result


# ── Finding files ────────────────────────────────────────────────────────────


def _find_files(
    base: str, recursive: bool, extensions: Iterable[str]
) -> Tuple[Set[str], Set[str], List[str]]:
    """Return audio files, other files, and links to directories, as names relative to *base*."""
    wanted = {extension.lower() for extension in extensions}

    def fail(exc: OSError) -> None:
        raise AudiokitError(f"Can't list a directory: {exc}") from exc

    audio: Set[str] = set()
    other: Set[str] = set()
    links: List[str] = []
    for folder, subfolders, filenames in os.walk(base, onerror=fail):
        subfolders[:] = [s for s in subfolders if recursive and not s.startswith(".")]
        paths = [os.path.join(folder, s) for s in subfolders]
        links += [_name(path, base) for path in paths if os.path.islink(path)]
        for filename in filenames:
            if not filename.startswith("."):
                is_audio = os.path.splitext(filename)[1].lower() in wanted
                (audio if is_audio else other).add(_name(os.path.join(folder, filename), base))
    return audio, other, sorted(links)


def _name(path: str, base: str) -> str:
    """Return *path* relative to *base* with ``/``, or absolute if it is somewhere else.

    Links in the directory part are resolved, so that a file has only one name.
    """
    folder, filename = os.path.split(path)
    path = os.path.join(os.path.realpath(folder), filename)
    if path.startswith(os.path.join(base, "")):
        path = os.path.relpath(path, base)
    return Path(path).as_posix()


# ── Splits ───────────────────────────────────────────────────────────────────


def _speaker_regex(pattern: Optional[str]) -> "Optional[re.Pattern[str]]":
    if pattern is None:
        return None
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"speaker_pattern is not a valid regular expression: {exc}") from exc
    if not regex.groups:
        raise ValueError("speaker_pattern needs a group for the speaker ID, such as '(spk[0-9]+)'.")
    return regex


def _read_split(
    manifest: Path,
    base: str,
    path_column: str,
    speaker_column: Optional[str],
    pattern: "Optional[re.Pattern[str]]",
) -> List[Tuple[str, str]]:
    """Return ``(name, speaker)`` for each row. The speaker is ``""`` if it is not known."""
    result = []
    columns: Set[str] = set()
    for line, row in _read_rows(manifest):
        columns.update(row)
        value = str(row.get(path_column) or "").strip()
        if not value:
            raise AudiokitError(
                f"{manifest}, line {line}: no value for the path column '{path_column}'. "
                f"Columns: {', '.join(sorted(columns))}"
            )
        options = [os.path.join(base, value), os.path.join(manifest.parent, value)]
        name = _name(next(filter(os.path.lexists, options), options[0]), base)
        speaker = row.get(speaker_column or "speaker")
        # pandas writes a column of integers as 1.0, 2.0 if one of them is missing
        speaker = "" if speaker is None else re.sub(r"^(\d+)\.0$", r"\1", str(speaker).strip())
        match = pattern.search(name) if pattern and not speaker else None
        if match:
            speaker = match["speaker" if "speaker" in pattern.groupindex else 1] or ""
        result.append((name, speaker))
    if not result:
        raise AudiokitError(f"The manifest lists no files: {manifest}")
    if not any(os.path.exists(os.path.join(base, name)) for name, _ in result):
        raise AudiokitError(
            f"{manifest}: none of the files exists, neither in {base} nor in "
            f"{os.path.abspath(manifest.parent)}. The first one is {result[0][0]}"
        )
    if speaker_column and speaker_column not in columns:
        raise AudiokitError(
            f"{manifest}: no speaker column '{speaker_column}'. Columns: {', '.join(sorted(columns))}"
        )
    return result


def _read_rows(manifest: Path) -> List[Tuple[int, dict]]:
    """Return ``(line_number, row)`` for all rows of a CSV, TSV, or JSON Lines file."""
    suffix = manifest.suffix.lower()
    if suffix not in (".csv", ".tsv", ".jsonl"):
        raise AudiokitError(f"A manifest must be a .csv, .tsv or .jsonl file: {manifest}")
    try:
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            if suffix == ".jsonl":
                # pandas writes NaN for a missing value
                rows = [
                    (number, json.loads(line, parse_constant=lambda _: None))
                    for number, line in enumerate(f, start=1)
                    if line.strip()
                ]
            else:
                # An open quote must not swallow the next rows. In .tsv files, transcripts
                # often have single quotes, and they need no quoting.
                if suffix == ".tsv":
                    reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                else:
                    reader = csv.DictReader(f, strict=True)
                rows = []
                for row in reader:
                    if any(row.pop(None, ())):
                        raise ValueError(f"line {reader.line_num} has more fields than the header")
                    rows.append((reader.line_num, row))
    except (OSError, ValueError, csv.Error) as exc:
        raise AudiokitError(f"Can't read the manifest {manifest}: {exc}") from exc
    for number, row in rows:
        if not isinstance(row, dict):
            raise AudiokitError(f"{manifest}, line {number}: expected a JSON object")
    return rows


# ── Comparing files ──────────────────────────────────────────────────────────


def _flag(files: Iterable[AudioReport], code: str) -> None:
    for report in files:
        if code not in report.issues:
            report.issues.append(code)


def _flag_durations(files: List[AudioReport], factor: Optional[float]) -> None:
    durations = [f.duration for f in files if f.status == "ok"]
    if factor is None or not durations:
        return
    median = float(np.median(durations))
    _flag((f for f in files if f.status == "ok" and f.duration < median / factor), "too_short")
    _flag((f for f in files if f.status == "ok" and f.duration > median * factor), "too_long")


def _format_of(report: AudioReport) -> tuple:
    return report.sample_rate, report.channels, report.format, report.subtype


def _flag_formats(files: List[AudioReport]) -> None:
    counts = Counter(_format_of(f) for f in files if f.status == "ok")
    if len(counts) > 1:
        usual = min(counts, key=lambda key: (-counts[key], key))
        _flag((f for f in files if f.status == "ok" and _format_of(f) != usual), "format_mismatch")


def _group(files: Iterable[AudioReport], key: Callable[[AudioReport], object]) -> Dict[object, list]:
    """Group files by *key*, leaving out those where it is ``None``."""
    groups: Dict[object, list] = {}
    for report in files:
        value = key(report)
        if value is not None:
            groups.setdefault(value, []).append(report)
    return groups


def _identical(files: List[AudioReport]) -> "List[Tuple[str, str, List[AudioReport]]]":
    """Return ``(match, hash, files)`` for all files with the same bytes or samples.

    Files with the same samples are left out if they also have the same bytes.
    Empty files are never identical audio.
    """
    files = [f for f in files if f.status != "empty"]
    groups = [("file", key, group) for key, group in _group(files, lambda f: f.sha256).items()]
    for key, group in _group(files, lambda f: f.pcm_sha256).items():
        if len({f.sha256 for f in group}) > 1:
            groups.append(("pcm", key, group))
    return groups


def _find_duplicates(files: List[AudioReport]) -> List[dict]:
    result = []
    for match, key, group in _identical(files):
        if len(group) > 1:
            _flag(group, "duplicate")
            result.append({"match": match, "hash": key, "files": [f.path for f in group]})
    return result


def _find_same_names(files: List[AudioReport]) -> List[dict]:
    result = []
    files = [f for f in files if f.sha256]  # without missing files
    for filename, group in _group(files, lambda f: f.path.rsplit("/", 1)[-1]).items():
        if len(group) > 1:
            hashes = {f.pcm_sha256 or f.sha256 for f in group}
            result.append({
                "name": filename,
                "identical_audio": len(hashes) == 1 and group[0].status != "empty",
                "files": [f.path for f in group],
            })
    return result


def _find_leakage(
    files: List[AudioReport],
    members: Dict[str, List[Tuple[str, str]]],
    manifests: "Mapping[str, Path | str]",
) -> dict:
    by_name = {f.path: f for f in files}
    speakers: Dict[str, Dict[str, Set[str]]] = {}
    summary = {}
    for split, rows in members.items():
        names = {name for name, _ in rows}
        known = {name for name, speaker in rows if speaker}
        for name in names:
            by_name[name].splits.append(split)
        for name, speaker in rows:
            if speaker:
                speakers.setdefault(speaker, {}).setdefault(split, set()).add(name)
                if speaker not in by_name[name].speakers:
                    by_name[name].speakers.append(speaker)
        summary[split] = {
            "manifest": os.fspath(manifests[split]),
            "files": len(names),
            "duration": math.fsum(by_name[name].duration or 0.0 for name in sorted(names)),
            "speakers": len({speaker for _, speaker in rows if speaker}),
            "files_without_speaker": len(names - known),
        }
    for report in files:
        report.speakers.sort()

    comparable = sum(1 for split in summary.values() if split["speakers"]) > 1
    return {
        "splits": summary,
        "files_in_no_split": sum(1 for f in files if not f.splits),
        "identical_audio": _shared_audio(files, list(members)) if len(members) > 1 else None,
        "speaker_overlap": _shared_speakers(by_name, speakers, list(members)) if comparable else None,
    }


def _shared_audio(files: List[AudioReport], order: List[str]) -> List[dict]:
    files = [f for f in files if f.splits]
    groups = _identical(files)
    # A file without a usable hash, e.g. a missing one, can still be listed in two splits.
    groups += [("path", None, [f]) for f in files if f.sha256 is None or f.status == "empty"]
    result = []
    for match, key, group in groups:
        found = {s: [f.path for f in group if s in f.splits] for s in order}
        found = {split: names for split, names in found.items() if names}
        if len(found) > 1:
            _flag(group, "split_leakage")
            result.append({"match": match, "hash": key, "splits": found})
    return result


def _shared_speakers(
    by_name: Dict[str, AudioReport], speakers: Dict[str, Dict[str, Set[str]]], order: List[str]
) -> List[dict]:
    result = []
    for speaker, found in sorted(speakers.items()):
        if len(found) > 1:
            splits = {split: sorted(found[split]) for split in order if split in found}
            _flag((by_name[name] for names in splits.values() for name in names), "speaker_overlap")
            result.append({"speaker": speaker, "splits": splits})
    return result


# ── Reporting ────────────────────────────────────────────────────────────────


def _count(values: Iterable[object]) -> Dict[str, int]:
    return {str(key): count for key, count in sorted(Counter(values).items())}


def _distribution(values: List[float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    percentiles = np.percentile(values, _PERCENTILES)
    return {
        "min": min(values),
        **{f"p{p}": float(value) for p, value in zip(_PERCENTILES, percentiles)},
        "max": max(values),
        "mean": math.fsum(values) / len(values),
    }


def _round_all(value: object) -> object:
    if isinstance(value, dict):
        return {key: _round_all(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_all(item) for item in value]
    return _rounded(value)


def _text_lines(report: DatasetReport) -> List[str]:
    """The terminal summary. ASCII, except for the file names and speaker IDs."""
    summary = report.summary()
    status = ", ".join(f"{count} {name}" for name, count in summary["status"].items())
    lines = [f"Audio dataset: {_printable(report.root)}", f"  files         {summary['files']} ({status})"]
    if report.skipped_files or report.skipped_links:
        lines.append(f"  skipped       {_skipped_text(report.skipped_files, report.skipped_links)}")
    spread = summary["duration"]
    if spread:
        lines.append(f"  duration      {_clock(summary['total_duration'])} in total")
        lines.append("  per file      " + ", ".join(f"{key} {value:.2f} s" for key, value in spread.items()))
        for title, unit, counts in (
            ("sample rates", " Hz", summary["sample_rates"]),
            ("channels", "", summary["channels"]),
        ):
            lines.append(f"  {title:<13} " + ", ".join(f"{key}{unit}: {n}" for key, n in counts.items()))
        formats = Counter()
        for entry in summary["formats"]:
            formats[f"{entry['format']}/{entry['subtype']}"] += entry["files"]
        lines.append("  formats       " + ", ".join(f"{key}: {n}" for key, n in sorted(formats.items())))

    lines += ["", "Warnings" if report.issues else "No warnings"]
    for code, names in report.issues.items():
        lines.append(f"  {code:<16}{len(names):>6}  {ISSUES[code]}: {_examples(names)}")
    if report.same_names:
        distinct = sum(not entry["identical_audio"] for entry in report.same_names)
        lines.append(
            f"  note: {len(report.same_names)} file names are used in several directories, "
            f"{distinct} of them for different audio"
        )
    if report.leakage:
        lines += ["", "Splits"] + _leakage_lines(report.leakage)
    return lines


def _skipped_text(files: Dict[str, int], links: List[str]) -> str:
    parts = [f"{count} {ext or 'without extension'}" for ext, count in files.items()]
    if links:
        parts.append(f"{len(links)} links to directories")
    return _printable(", ".join(parts))


def _leakage_lines(leakage: dict) -> List[str]:
    lines = []
    has_speakers = any(info["speakers"] for info in leakage["splits"].values())
    for split, info in leakage["splits"].items():
        line = f"  {split:<14}{info['files']} files, {_clock(info['duration'])}, {info['speakers']} speakers"
        if has_speakers and info["files_without_speaker"]:
            line += f", {info['files_without_speaker']} files without speaker ID"
        lines.append(line)
    if leakage["files_in_no_split"]:
        lines.append(f"  {leakage['files_in_no_split']} files are in no split")
    for title, key, missing in (
        ("identical audio", "identical_audio", "there is only one split"),
        ("speaker overlap", "speaker_overlap", "fewer than two splits have speaker IDs"),
    ):
        found = leakage[key]
        if found is None:
            lines.append(f"  {title}: not checked, {missing}")
            continue
        lines.append(f"  {title}: {len(found) or 'none'}")
        for entry in found[:_EXAMPLES]:
            evidence = "; ".join(f"{split}: {_examples(names)}" for split, names in entry["splits"].items())
            lines.append(f"    {_printable(entry['speaker']) + ' - ' if 'speaker' in entry else ''}{evidence}")
        if len(found) > _EXAMPLES:
            lines.append(f"    and {len(found) - _EXAMPLES} more")
    return lines


def _examples(names: List[str]) -> str:
    more = f" and {len(names) - _EXAMPLES} more" if len(names) > _EXAMPLES else ""
    return ", ".join(map(_printable, names[:_EXAMPLES])) + more


def _printable(text: str) -> str:
    """Escape line breaks and other control characters."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds, 1), 60)
    return f"{int(minutes // 60)}:{int(minutes % 60):02d}:{seconds:04.1f}"


__all__ = [
    "AUDIO_EXTENSIONS",
    "ISSUES",
    "DatasetReport",
    "audit_dataset",
]
