"""Dataset summary, duplicates, leakage between splits, and the reports."""

import csv
import json
import os

import numpy as np
import pytest
import soundfile as sf

from audiokit import AudiokitError, AuditThresholds, audit_dataset
from audiokit.testing import make_noise, make_silence, make_sine, write_mono_wav

SR = 16000


def _tone(freq=200.0, duration=1.0, sr=SR):
    return make_sine(freq, duration, sr, amplitude=0.5)


@pytest.fixture
def dataset(tmp_path):
    """Return ``add(name, signal, sr)``, which writes a file below ``add.root``."""

    def add(name, signal=None, sr=SR):
        path = add.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # Not FLOAT: libsndfile puts the time into such files, so copies would differ.
        sf.write(str(path), _tone(sr=sr) if signal is None else signal, sr, format="WAV", subtype="PCM_16")
        return str(path)

    add.root = tmp_path / "data"
    add.root.mkdir()
    return add


def _manifest(tmp_path, split, rows, columns=("file", "speaker")):
    path = tmp_path / f"{split}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


# ── Finding files ────────────────────────────────────────────────────────────


def test_files_are_sorted_and_others_are_counted(dataset):
    for name in ("b.wav", "sub/a.WAV", "a.wav", ".hidden.wav", ".git/x.wav"):
        dataset(name)
    for name in ("notes.txt", "sub/b.txt", "talk.m4a", "README"):
        (dataset.root / name).write_text("x")
    report = audit_dataset(dataset.root)
    assert [f.path for f in report.files] == ["a.wav", "b.wav", "sub/a.WAV"]
    assert report.skipped_files == {"": 1, ".m4a": 1, ".txt": 2}
    assert [f.path for f in audit_dataset(dataset.root, recursive=False).files] == ["a.wav", "b.wav"]
    assert [f.path for f in audit_dataset(dataset.root, extensions=[".M4A"]).files] == ["talk.m4a"]


def test_dataset_without_audio_is_an_error(tmp_path):
    with pytest.raises(AudiokitError, match="No audio files"):
        audit_dataset(tmp_path)
    with pytest.raises(AudiokitError, match="Not a directory"):
        audit_dataset(tmp_path / "missing")
    (tmp_path / "talk.m4a").touch()
    with pytest.raises(AudiokitError, match=r"\(skipped: 1 \.m4a\)"):
        audit_dataset(tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_broken_link_is_reported(dataset):
    dataset("a.wav")
    (dataset.root / "b.wav").symlink_to("missing.wav")
    assert audit_dataset(dataset.root).issues == {"unreadable": ["b.wav"]}


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_linked_directories_are_reported(dataset, tmp_path):
    dataset("a.wav")
    write_mono_wav(tmp_path / "other" / "b.wav", _tone(300.0), SR)
    (dataset.root / "more").symlink_to(tmp_path / "other")
    report = audit_dataset(dataset.root)
    assert ([f.path for f in report.files], report.skipped_links) == (["a.wav"], ["more"])
    assert report.to_dict()["summary"]["skipped_links"] == ["more"]
    assert "skipped       1 links to directories" in str(report)


# ── Summary ──────────────────────────────────────────────────────────────────


def test_summary(dataset):
    for number, seconds in enumerate([1.0, 2.0, 3.0, 4.0]):
        dataset(f"{number}.wav", _tone(200.0 + number, seconds))
    dataset("8k.wav", _tone(300.0, 2.0, 8000), 8000)
    sf.write(str(dataset.root / "stereo.wav"), np.stack([_tone(400.0), _tone(500.0)], axis=1), SR, subtype="PCM_16")
    (dataset.root / "broken.wav").write_bytes(b"RIFF")
    report = audit_dataset(dataset.root)
    summary = report.summary()
    assert (summary["files"], summary["status"]) == (7, {"ok": 6, "unreadable": 1})
    assert summary["total_duration"] == 13.0
    durations = [1.0, 1.0, 2.0, 2.0, 3.0, 4.0]
    assert summary["duration"]["p50"] == 2.0
    assert summary["duration"]["p95"] == np.percentile(durations, 95)
    assert (summary["duration"]["min"], summary["duration"]["max"]) == (1.0, 4.0)
    assert summary["sample_rates"] == {"8000": 1, "16000": 5}
    assert summary["channels"] == {"1": 5, "2": 1}
    assert summary["formats"][0] == {
        "sample_rate": SR, "channels": 1, "format": "WAV", "subtype": "PCM_16", "files": 4,
    }
    assert report.issues == {"unreadable": ["broken.wav"], "format_mismatch": ["8k.wav", "stereo.wav"]}


def test_quality_warnings(dataset):
    dataset("good.wav")
    dataset("silent.wav", make_silence(1.0, SR))
    dataset("clipped.wav", np.clip(_tone() * 4, -1, 1))
    dataset("offset.wav", _tone() * 0.5 + 0.2)
    report = audit_dataset(dataset.root)
    assert report.issues == {"silent": ["silent.wav"], "clipping": ["clipped.wav"], "dc_offset": ["offset.wav"]}
    loose = AuditThresholds(max_clipping_ratio=1, max_dc_offset=None, max_silence_ratio=None)
    assert audit_dataset(dataset.root, thresholds=loose).issues == {}


def test_duration_far_from_the_median(dataset):
    for number in range(5):
        dataset(f"{number}.wav", _tone(200.0 + number, 2.0))
    dataset("long.wav", _tone(300.0, 21.0))
    dataset("short.wav", _tone(300.0, 0.15))
    assert audit_dataset(dataset.root).issues == {"too_short": ["short.wav"], "too_long": ["long.wav"]}
    no_factor = AuditThresholds(duration_factor=None)
    assert audit_dataset(dataset.root, thresholds=no_factor).issues == {}


# ── Duplicates ───────────────────────────────────────────────────────────────


def test_identical_audio_under_different_names(dataset):
    dataset("a.wav")
    dataset("sub/b.wav")
    dataset("c.wav", _tone(300.0))
    report = audit_dataset(dataset.root)
    (group,) = report.duplicates
    assert (group["match"], group["files"]) == ("file", ["a.wav", "sub/b.wav"])
    assert group["hash"] == report.files[0].sha256
    assert report.issues == {"duplicate": ["a.wav", "sub/b.wav"]}
    assert report.same_names == []


def test_different_audio_under_identical_names(dataset):
    dataset("s1/001.wav", _tone(200.0))
    dataset("s2/001.wav", _tone(300.0))
    dataset("s1/002.wav", _tone(400.0))
    dataset("s2/002.wav", _tone(400.0))
    report = audit_dataset(dataset.root)
    assert report.same_names == [
        {"name": "001.wav", "identical_audio": False, "files": ["s1/001.wav", "s2/001.wav"]},
        {"name": "002.wav", "identical_audio": True, "files": ["s1/002.wav", "s2/002.wav"]},
    ]
    assert [group["files"] for group in report.duplicates] == [["s1/002.wav", "s2/002.wav"]]


def test_same_samples_in_different_formats_need_pcm_hash(dataset):
    samples = (_tone() * 32767).astype(np.int16)
    for name in ("a.wav", "a.flac"):
        sf.write(str(dataset.root / name), samples, SR, subtype="PCM_16")
    assert audit_dataset(dataset.root).duplicates == []
    (group,) = audit_dataset(dataset.root, pcm_hash=True).duplicates
    assert (group["match"], group["files"]) == ("pcm", ["a.flac", "a.wav"])


def test_identical_names_with_the_same_samples_or_without_a_file(dataset, tmp_path):
    samples = (_tone() * 32767).astype(np.int16)
    for folder, subtype in (("s1", "PCM_16"), ("s2", "PCM_24")):
        (dataset.root / folder).mkdir()
        sf.write(str(dataset.root / folder / "a.wav"), samples, SR, subtype=subtype)
    manifest = _manifest(tmp_path, "train", [("s1/a.wav", ""), ("gone1/b.wav", ""), ("gone2/b.wav", "")])
    for pcm_hash in (False, True):
        report = audit_dataset(dataset.root, pcm_hash=pcm_hash, splits={"train": manifest})
        assert report.same_names == [
            {"name": "a.wav", "identical_audio": pcm_hash, "files": ["s1/a.wav", "s2/a.wav"]}
        ]


def test_empty_files_are_not_duplicates(dataset):
    dataset("a.wav")
    for name in ("b.wav", "c.wav"):
        (dataset.root / name).touch()
    report = audit_dataset(dataset.root)
    assert (report.duplicates, report.issues) == ([], {"empty": ["b.wav", "c.wav"]})


# ── Leakage ──────────────────────────────────────────────────────────────────


def test_leakage_reports_the_evidence(dataset, tmp_path):
    for number in range(5):
        dataset(f"{number}.wav", _tone(200.0 + 50 * number))
    dataset("copy.wav", _tone(200.0))
    splits = {
        "train": _manifest(tmp_path, "train", [("0.wav", "anna"), ("1.wav", "ben"), ("2.wav", "cho")]),
        "validation": _manifest(tmp_path, "validation", [("3.wav", "ben")]),
        "test": _manifest(tmp_path, "test", [("copy.wav", "dan"), ("2.wav", "cho")]),
    }
    report = audit_dataset(dataset.root, splits=splits)
    hashes = {f.path: f.sha256 for f in report.files}
    assert report.leakage["identical_audio"] == [
        {"match": "file", "hash": hashes["0.wav"], "splits": {"train": ["0.wav"], "test": ["copy.wav"]}},
        {"match": "file", "hash": hashes["2.wav"], "splits": {"train": ["2.wav"], "test": ["2.wav"]}},
    ]
    assert report.leakage["speaker_overlap"] == [
        {"speaker": "ben", "splits": {"train": ["1.wav"], "validation": ["3.wav"]}},
        {"speaker": "cho", "splits": {"train": ["2.wav"], "test": ["2.wav"]}},
    ]
    assert report.leakage["files_in_no_split"] == 1
    assert report.leakage["splits"]["train"] == {
        "manifest": str(splits["train"]), "files": 3, "duration": 3.0, "speakers": 3, "files_without_speaker": 0,
    }
    assert report.issues["split_leakage"] == ["0.wav", "2.wav", "copy.wav"]
    assert report.issues["speaker_overlap"] == ["1.wav", "2.wav", "3.wav"]
    by_name = {f.path: f for f in report.files}
    assert (by_name["2.wav"].splits, by_name["2.wav"].speakers) == (["train", "test"], ["cho"])


def test_same_samples_in_two_splits(dataset, tmp_path):
    samples = (_tone() * 32767).astype(np.int16)
    for name in ("a.wav", "b.flac"):
        sf.write(str(dataset.root / name), samples, SR, subtype="PCM_16")
    splits = {"train": _manifest(tmp_path, "train", [("a.wav", "")]), "test": _manifest(tmp_path, "test", [("b.flac", "")])}
    assert audit_dataset(dataset.root, splits=splits).leakage["identical_audio"] == []
    (found,) = audit_dataset(dataset.root, splits=splits, pcm_hash=True).leakage["identical_audio"]
    assert (found["match"], found["splits"]) == ("pcm", {"train": ["a.wav"], "test": ["b.flac"]})


def test_speakers_are_never_taken_from_names_unless_asked(dataset, tmp_path):
    for number, name in enumerate(["spk1/a.wav", "spk1/b.wav", "spk2/c.wav"]):
        dataset(name, _tone(200.0 + 50 * number))
    splits = {
        "train": _manifest(tmp_path, "train", [["spk1/a.wav"]], ["file"]),
        "test": _manifest(tmp_path, "test", [["spk1/b.wav"], ["spk2/c.wav"]], ["file"]),
    }
    report = audit_dataset(dataset.root, splits=splits)
    assert report.leakage["speaker_overlap"] is None                         # not checked, not "none"
    assert "speaker overlap: not checked" in str(report)
    assert all(f.speakers == [] for f in report.files)
    for pattern in (r"(spk\d+)/", r"(x)?(?P<speaker>spk\d+)"):
        report = audit_dataset(dataset.root, splits=splits, speaker_pattern=pattern)
        assert report.leakage["speaker_overlap"] == [
            {"speaker": "spk1", "splits": {"train": ["spk1/a.wav"], "test": ["spk1/b.wav"]}}
        ]


def test_speaker_in_the_manifest_wins_over_the_pattern(dataset, tmp_path):
    dataset("spk1_a.wav"), dataset("spk1_b.wav", _tone(300.0))
    splits = {
        "train": _manifest(tmp_path, "train", [("spk1_a.wav", "x")]),
        "test": _manifest(tmp_path, "test", [("spk1_b.wav", "")]),
    }
    report = audit_dataset(dataset.root, splits=splits, speaker_pattern="(spk1)")
    assert [f.speakers for f in report.files] == [["x"], ["spk1"]]
    assert report.leakage["speaker_overlap"] == []


@pytest.mark.parametrize("pattern", ["spk1", "(spk"])
def test_wrong_speaker_pattern(dataset, pattern):
    dataset("a.wav")
    with pytest.raises(ValueError, match="speaker_pattern"):
        audit_dataset(dataset.root, speaker_pattern=pattern)


def test_manifest_formats_and_paths(dataset, tmp_path):
    """Relative to the dataset, relative to the manifest, and absolute; CSV, TSV and JSON Lines."""
    a, b = dataset("a.wav"), dataset("sub/b.wav", _tone(300.0))
    outside = write_mono_wav(tmp_path / "other" / "c.wav", _tone(400.0), SR)
    (tmp_path / "train.csv").write_text("path;x,utt\n", encoding="utf-8")
    (tmp_path / "train.csv").write_text("\ufeffaudio,spk\n./a.wav,1\nsub/../a.wav,1\n", encoding="utf-8")
    (tmp_path / "validation.tsv").write_text(f"audio\tspk\n{b}\t2\n", encoding="utf-8")
    (tmp_path / "test.jsonl").write_text('{"audio": "other/c.wav", "spk": 1}\n\n' + json.dumps({"audio": a}) + "\n")
    splits = {"train": tmp_path / "train.csv", "validation": tmp_path / "validation.tsv", "test": tmp_path / "test.jsonl"}
    report = audit_dataset(dataset.root, splits=splits, path_column="audio", speaker_column="spk")
    names = sorted([os.path.realpath(outside).replace(os.sep, "/"), "a.wav", "sub/b.wav"])
    assert [f.path for f in report.files] == names
    assert report.leakage["splits"]["train"]["files"] == 1
    assert [found["splits"] for found in report.leakage["identical_audio"]] == [{"train": ["a.wav"], "test": ["a.wav"]}]
    assert [found["speaker"] for found in report.leakage["speaker_overlap"]] == ["1"]


def test_file_that_is_missing_but_listed_twice(dataset, tmp_path):
    dataset("a.wav"), dataset("b.wav", _tone(300.0))
    splits = {
        "train": _manifest(tmp_path, "train", [("a.wav", ""), ("gone.wav", "")]),
        "test": _manifest(tmp_path, "test", [("b.wav", ""), ("gone.wav", "")]),
    }
    report = audit_dataset(dataset.root, splits=splits)
    assert report.issues == {"unreadable": ["gone.wav"], "split_leakage": ["gone.wav"]}
    assert report.leakage["identical_audio"] == [
        {"match": "path", "hash": None, "splits": {"train": ["gone.wav"], "test": ["gone.wav"]}}
    ]


def test_empty_file_that_is_listed_twice(dataset, tmp_path):
    dataset("a.wav"), dataset("b.wav"), dataset("copy_in_no_split.wav")
    (dataset.root / "empty.wav").touch()
    splits = {
        "train": _manifest(tmp_path, "train", [("a.wav", ""), ("empty.wav", "")]),
        "test": _manifest(tmp_path, "test", [("b.wav", ""), ("empty.wav", "")]),
    }
    report = audit_dataset(dataset.root, splits=splits)
    assert report.issues["split_leakage"] == ["a.wav", "b.wav", "empty.wav"]
    assert report.issues["duplicate"] == ["a.wav", "b.wav", "copy_in_no_split.wav"]


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_paths_through_links(dataset, tmp_path):
    """A file has one name, and ".." is relative to the target of a link, as for ``open``."""
    dataset("wavs/a.wav")
    (dataset.root / "meta").mkdir()
    _manifest(dataset.root / "meta", "train", [("../wavs/a.wav", "")])
    (tmp_path / "exp").mkdir()
    (tmp_path / "exp" / "meta").symlink_to(dataset.root / "meta")
    (dataset.root / "link").symlink_to(dataset.root / "wavs")
    splits = {
        "train": tmp_path / "exp" / "meta" / "train.csv",
        "test": _manifest(tmp_path, "test", [("link/a.wav", "")]),
    }
    report = audit_dataset(dataset.root, splits=splits)
    assert [(f.path, f.status, f.splits) for f in report.files] == [("wavs/a.wav", "ok", ["train", "test"])]


def test_quotes_in_transcripts_do_not_swallow_rows(dataset, tmp_path):
    for number in range(3):
        dataset(f"{number}.wav", _tone(200.0 + 50 * number))
    text = 'file\ttext\tspeaker\n0.wav\t"Hello, he said.\tx\n1.wav\t"Yes" is short\ty\n2.wav\tok\tz\n'
    (tmp_path / "train.tsv").write_text(text)
    report = audit_dataset(dataset.root, splits={"train": tmp_path / "train.tsv"})
    assert [f.speakers for f in report.files] == [["x"], ["y"], ["z"]]


def test_speaker_ids_from_pandas(dataset, tmp_path):
    """Integers with missing values become 1.0 and NaN."""
    for number in range(4):
        dataset(f"{number}.wav", _tone(200.0 + 50 * number))
    (tmp_path / "train.jsonl").write_text('{"file": "0.wav", "speaker": NaN}\n{"file": "1.wav", "speaker": 1.0}\n')
    (tmp_path / "test.jsonl").write_text('{"file": "2.wav", "speaker": NaN}\n{"file": "3.wav", "speaker": 1}\n')
    splits = {split: tmp_path / f"{split}.jsonl" for split in ("train", "test")}
    leakage = audit_dataset(dataset.root, splits=splits).leakage
    assert leakage["speaker_overlap"] == [{"speaker": "1", "splits": {"train": ["1.wav"], "test": ["3.wav"]}}]
    assert leakage["splits"]["train"]["files_without_speaker"] == 1


def test_one_split_is_not_compared(dataset, tmp_path):
    dataset("a.wav")
    report = audit_dataset(dataset.root, splits={"train": _manifest(tmp_path, "train", [("a.wav", "x")])})
    assert (report.leakage["identical_audio"], report.leakage["speaker_overlap"]) == (None, None)


@pytest.mark.parametrize("name, text, options, message", [
    ("m.csv", "path\na.wav\n", {}, r"line 2: no value for the path column 'file'\. Columns: path"),
    ("m.csv", "file,speaker\na.wav,x\n,y\n", {}, "line 3"),
    ("m.csv", "file\n", {}, "lists no files"),
    ("m.csv", "file\ndata/x.wav\ny.wav\n", {}, "none of the files exists.* The first one is data/x.wav"),
    ("m.csv", "file,text,speaker\na.wav,well, yes,s1\n", {}, "line 2 has more fields than the header"),
    ("m.csv", 'file,text\na.wav,"Hello\nb.wav,x\n', {}, "unexpected end of data"),
    ("m.csv", "file\na.wav\n", {"speaker_column": "speaker"}, "no speaker column 'speaker'"),
    ("m.jsonl", "[1]\n", {}, "line 1: expected a JSON object"),
    ("m.jsonl", "{\n", {}, "Can't read the manifest"),
    ("m.txt", "a.wav\n", {}, "must be a .csv"),
    ("m.csv", None, {}, "Can't read the manifest"),
])
def test_wrong_manifest(dataset, tmp_path, name, text, options, message):
    dataset("a.wav")
    if text is not None:
        (tmp_path / name).write_text(text)
    with pytest.raises(AudiokitError, match=message):
        audit_dataset(dataset.root, splits={"train": tmp_path / name}, **options)


# ── Reports ──────────────────────────────────────────────────────────────────


@pytest.fixture
def messy(dataset, tmp_path):
    """A dataset with every kind of problem, and its arguments for ``audit_dataset``."""
    dataset("good/a.wav"), dataset("good/b.wav", _tone(250.0))
    dataset("copy, of \"a\".wav")
    dataset("日本語.wav", make_noise(1.0, SR, 0.1))
    dataset("silent.wav", make_silence(1.0, SR))
    with_nan = _tone(350.0)
    with_nan[100] = np.nan
    sf.write(str(dataset.root / "nan.wav"), with_nan, SR, subtype="FLOAT")
    (dataset.root / "broken.wav").write_bytes(b"RIFF")
    splits = {
        "train": _manifest(tmp_path, "train", [("good/a.wav", "s1"), ("good/b.wav", "s2")]),
        "test": _manifest(tmp_path, "test", [("copy, of \"a\".wav", "s3"), ("日本語.wav", "s2")]),
    }
    return dataset.root, {"splits": splits, "pcm_hash": True}


def test_json_report(messy, tmp_path):
    root, options = messy
    report = audit_dataset(root, **options)
    report.to_json(tmp_path / "new" / "report.json")
    text = (tmp_path / "new" / "report.json").read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} is not JSON"))
    assert "日本語.wav" in text
    assert data["schema_version"] == 1
    assert data["thresholds"]["silence_dbfs"] == -60.0
    assert data["summary"]["status"] == {"ok": 6, "unreadable": 1}
    assert data["issues"] == report.issues
    assert data["issues"]["non_finite"] == ["nan.wav"]
    assert data["leakage"]["speaker_overlap"][0]["speaker"] == "s2"
    assert [f["path"] for f in data["files"]] == [f.path for f in report.files]


def test_csv_report(messy, tmp_path):
    root, options = messy
    audit_dataset(root, **options).to_csv(tmp_path / "files.csv")
    with (tmp_path / "files.csv").open(newline="", encoding="utf-8") as f:
        rows = {row["path"]: row for row in csv.DictReader(f)}
    assert len(rows) == 7
    assert rows["good/a.wav"]["issues"] == "duplicate;split_leakage"
    assert (rows["good/a.wav"]["sample_rate"], rows["good/a.wav"]["duration"]) == ("16000", "1.0")
    assert (rows["copy, of \"a\".wav"]["splits"], rows["broken.wav"]["peak"]) == ("test", "")


def test_reports_are_reproducible(messy, tmp_path):
    root, options = messy
    for number in "12":
        report = audit_dataset(root, **options)
        report.to_json(tmp_path / f"{number}.json")
        report.to_csv(tmp_path / f"{number}.csv")
    for suffix in ("json", "csv"):
        assert (tmp_path / f"1.{suffix}").read_bytes() == (tmp_path / f"2.{suffix}").read_bytes()


def test_audio_files_are_not_changed(messy, tmp_path):
    root, options = messy
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    report = audit_dataset(root, **options)
    for write in (report.to_json, report.to_csv):
        for path in (root / "good" / ".." / "good" / "a.wav", options["splits"]["train"]):
            with pytest.raises(AudiokitError, match="would overwrite an audio file or manifest"):
                write(path)
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("link", [os.link, os.symlink])
def test_report_does_not_overwrite_an_input_through_a_link(messy, tmp_path, link):
    root, options = messy
    report = audit_dataset(root, **options)
    for number, source in enumerate((root / "good" / "a.wav", options["splits"]["train"])):
        before = source.read_bytes()
        output = tmp_path / f"output{number}"
        try:
            link(source, output)
        except OSError:
            pytest.skip("the file system has no such links")
        for write in (report.to_json, report.to_csv):
            with pytest.raises(AudiokitError, match="would overwrite an audio file or manifest"):
                write(output)
        assert source.read_bytes() == before


def test_report_replaces_an_older_report_with_links(dataset, tmp_path):
    dataset("a.wav")
    (tmp_path / "old.json").write_text("old")
    os.link(tmp_path / "old.json", tmp_path / "backup.json")
    audit_dataset(dataset.root).to_json(tmp_path / "old.json")
    assert json.loads((tmp_path / "old.json").read_text())["schema_version"] == 1


def test_report_that_cannot_be_written(dataset, tmp_path):
    dataset("a.wav")
    (tmp_path / "file").touch()
    with pytest.raises(AudiokitError, match="Can't write the report"):
        audit_dataset(dataset.root).to_json(tmp_path / "file" / "report.json")


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_full_disk_is_an_error_without_traceback(dataset):
    dataset("a.wav")
    report = audit_dataset(dataset.root)
    for write in (report.to_json, report.to_csv):
        with pytest.raises(AudiokitError, match="Can't write the report"):
            write("/dev/full")


def test_text_summary(messy):
    root, options = messy
    text = str(audit_dataset(root, **options))
    assert "files         7 (6 ok, 1 unreadable)" in text
    assert "0:00:06.0 in total" in text
    assert "silent               1  (almost) only silence: silent.wav" in text
    assert "identical audio: 1\n    train: good/a.wav; test: copy, of \"a\".wav" in text
    assert "speaker overlap: 1\n    s2 - train: good/b.wav; test: 日本語.wav" in text


def test_dataset_without_readable_files(dataset):
    (dataset.root / "a.wav").write_bytes(b"RIFF")
    report = audit_dataset(dataset.root)
    assert (report.summary()["duration"], report.summary()["total_duration"]) == (None, 0)
    assert "1 unreadable" in str(report)


def test_progress(dataset, capsys):
    dataset("a.wav"), dataset("b.wav", _tone(300.0))
    audit_dataset(dataset.root)
    assert capsys.readouterr() == ("", "")
    audit_dataset(dataset.root, progress=True)
    assert capsys.readouterr() == ("", "\r  1/2 files\r  2/2 files\n")
