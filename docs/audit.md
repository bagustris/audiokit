# Audio dataset audit

Check a dataset before you train or evaluate a model on it: broken files, level and
clipping problems, mixed formats, duplicates, and leakage between splits.

```bash
audiokit audit ./dataset --recursive --output report.json --csv files.csv
```

```python
from audiokit import audit_dataset, inspect_audio

report = inspect_audio("sample.wav")          # one file
print(report.status, report.duration, report.rms_dbfs, report.issues)

summary = audit_dataset("dataset/")           # a directory
print(summary)                                # the text that the command prints
summary.to_json("report.json")
summary.to_csv("files.csv")
```

The audio files are only read, and a report is never written over one of them or over a manifest. The same
dataset always gives the same report: files are sorted by name, and there are no dates in it.
[`examples/audit`](../examples/audit) has a complete example with its reports.

## Measurements

A file is decoded in blocks of about 65,000 samples, so long recordings do not need
more memory (except 800 bytes per second of audio for the SNR). Samples are `float64`, and
**full scale is 1.0**. *x* is a sample, *N* the number of samples of all channels together.

| Field | Definition | Limits |
|---|---|---|
| `sample_rate`, `channels`, `format`, `subtype` | From the header, with the names of [soundfile](https://python-soundfile.readthedocs.io) (`WAV`, `PCM_16`) | A file that was converted from 8 kHz to 16 kHz counts as 16 kHz |
| `frames` | Decoded samples per channel | |
| `duration` | `frames / sample_rate`, in seconds | |
| `peak`, `peak_dbfs` | max \|x\| over all channels; 20 log10(peak) | Float files can be over 1.0. Peaks between the samples are not measured (no true peak) |
| `rms`, `rms_dbfs` | sqrt(Σx² / N) over all channels; 20 log10(rms) | A full-scale sine has -3 dBFS. This is not loudness (LUFS), and silence in the recording lowers it |
| `dc_offset` | Mean of each channel; the one furthest from zero, with its sign | Short or very low-pitched recordings have a mean that is not zero without any offset |
| `clipping_ratio` | Part of the *N* samples that are in a **run of 3 or more** samples of one channel with \|x\| ≥ `clip_level` | See below |
| `silence_ratio` | Part of the recording in 20 ms frames with a power below `silence_dbfs`: mean of (*x* - mean of the channel in this frame)² over all channels | An absolute level: a quiet recording can be "silent", and background noise is not. An offset does not matter |
| `snr_db` | `estimate_snr` of audiokit, on the mean of all channels, with 20 ms windows every 10 ms: mean log energy of the loudest quarter of the frames minus that of the quietest quarter | An estimate for speech with pauses. A steady tone, music, or speech without pauses gives a low value although it is clean. **Digital silence** (zero padding, noise gates) counts as the noise, so 50 ms of it can already make the value of a short recording much too high, and a noisy file then passes `min_snr_db`. Values over about 70 dB are usually a sign of this, but lower ones can be wrong too |
| `non_finite` | Number of NaN and infinite samples (float files only) | They are left out of `peak`, `rms` and `dc_offset`, and count as 0 in the other measurements |
| `sha256` | SHA-256 of the file | |
| `pcm_sha256` | With `pcm_hash=True`: SHA-256 of the sample rate, the number of channels, and the decoded samples | See [Duplicates](#duplicates) |

`None` (an empty cell in the CSV) means that there is no value: the level in dB of digital
silence, or the SNR of a recording that is silent or shorter than one window.

**Clipping.** A peak-normalized recording touches full scale for one or two samples. A clipped
one stays there, so only runs count. For 8-bit, µ-law and A-law files, `clip_level` is relative
to their largest value (0.98 to 0.99). Clipping is *not* found if the recording was made quieter,
filtered, or resampled afterwards, or compressed with a lossy codec such as MP3. A low tone at
exactly full scale can be counted although it is not clipped.

**Status.** Every file has one:

| `status` | Meaning |
|---|---|
| `ok` | All samples were decoded. Only these files have measurements and count in the statistics |
| `empty` | 0 bytes, or a header without samples |
| `unreadable` | Can't be opened: missing, no permission, not audio, or an unknown format |
| `corrupted` | Damaged or cut off: the header announces more data than there is, or decoding fails |

`error` says what is wrong. Some damage can't be seen: random bytes inside PCM data are valid
samples, a cut-off Ogg file can look like a shorter one, and an MP3 without a Xing or Info header
does not say how long it is. For such an MP3 with a variable bit rate, the length can also be wrong.

## Warnings

All limits are **heuristics**, not standards. Set them for your data with `AuditThresholds` or
the options of the command. `None` (`none` on the command line) turns a warning off.

| Code | Warns if | Setting | Default |
|---|---|---|---|
| `unreadable`, `corrupted`, `empty` | the status is not `ok` | | |
| `non_finite` | there is a NaN or infinite sample | | |
| `silent` | `silence_ratio` is over the limit | `max_silence_ratio` | 0.95 |
| `clipping` | `clipping_ratio` is over the limit | `max_clipping_ratio` | 0.001 |
| `dc_offset` | \|`dc_offset`\| is over the limit | `max_dc_offset` | 0.01 |
| `low_snr` | `snr_db` is under the limit | `min_snr_db` | off |
| `too_short` | `duration` is under the limit | `min_duration` | 0.1 s |
| `too_long` | `duration` is over the limit | `max_duration` | off |
| `too_short`, `too_long` | the file is this many times shorter or longer than the median of the dataset | `duration_factor` | 10 |
| `format_mismatch` | sample rate, channels, format and subtype are not the most common combination | | |
| `duplicate` | another file has the same audio | | |
| `split_leakage` | the same audio is in several splits | | |
| `speaker_overlap` | a speaker of the file is in several splits | | |

Two settings change the measurements: `clip_level` (0.999 of full scale) and `silence_dbfs` (-60).

```python
from audiokit import AuditThresholds
audit_dataset("dataset/", thresholds=AuditThresholds(min_duration=1.0, max_duration=30.0, min_snr_db=15))
```

`--fail-on` makes the command exit with status 3 if there are certain warnings, for example in a
training script. Status 1 is an error, and 2 a wrong command line. It is also an error to name
`low_snr` without `--min-snr-db`, `split_leakage` without the manifests of two splits, or
`speaker_overlap` if a split has no speaker IDs, because these were not checked. `any` means all
warnings that were given, and a warning that you turned off with `none` never fails.

```bash
audiokit audit ./dataset --quiet --train train.csv --test test.csv \
    --fail-on corrupted,split_leakage,speaker_overlap && python train.py
```

## Duplicates

- `"match": "file"`: the files have the same SHA-256.
- `"match": "pcm"`, only with `pcm_hash=True` or `--pcm-hash`: the files are different, but every
  decoded sample is the same. This finds lossless copies in another container or a higher bit
  depth, such as WAV and FLAC. The sample rate and the channels must be the same too.

Both are exact. A copy that was resampled, trimmed, changed in level, or compressed with a lossy
codec is **not** found. Files without samples are never duplicates.

Use `pcm_hash` for float WAV files: many programs, such as soundfile, store the time in them, so the
same samples written twice have a different SHA-256.

`same_names` lists file names that are used in several directories. This is only a note, because
names such as `s1/001.wav` and `s2/001.wav` are normal. `identical_audio` says if the files are
duplicates as defined above, so without `pcm_hash` a 16-bit and a 24-bit copy are "different".

## Leakage between splits

```bash
audiokit audit ./dataset --train train.csv --validation dev.csv --test test.csv --speaker-column spk
```

```python
audit_dataset("dataset/", splits={"train": "train.csv", "test": "test.csv"}, speaker_column="spk")
```

A manifest is a `.csv` or `.tsv` file with a header, or a `.jsonl` file with one object per line.
`path_column` (default `file`) has the path, absolute or relative to the dataset or, if it does not
exist there, to the manifest. In Python, the splits can have any names.

Files that are listed but missing are `unreadable`, with the path relative to the dataset. If the
same missing path is in two manifests, it counts as one file (`"match": "path"`). It is an error if
*none* of the files of a manifest exists, or if a row has more fields than the header. Quotes are
normal characters in `.tsv` files, because transcripts often have single ones.

`leakage` has the evidence for every overlap:

```json
"identical_audio": [{"match": "file", "hash": "5f0c...", "splits": {"train": ["a.wav"], "test": ["b.wav"]}}],
"speaker_overlap": [{"speaker": "s03", "splits": {"train": ["c.wav"], "test": ["d.wav", "e.wav"]}}]
```

An empty list means that nothing was found. `null` means **not checked**: there is only one split,
or fewer than two splits have speaker IDs. `files_without_speaker` says how many files of a split
could not be compared.

Speaker IDs come from `speaker_column` (by default `speaker`, if the manifest has it) and are
compared as text: `s1` and `S1` are different. Only `1.0` is the same as `1`, because pandas writes
integers like this if a value is missing. audiokit never guesses them from file names. If your
names contain the ID, say how with a regular expression; its first group, or the group `speaker`, is
the ID. It is used for files without an ID in the manifest.

```bash
audiokit audit ./dataset --train train.csv --test test.csv --speaker-pattern '^(spk[0-9]+)/'
```

## Which files are checked

Files with the extensions in `audiokit.audit.AUDIO_EXTENSIONS`, plus all files in the manifests.
Subdirectories are included, unless you use `--no-recursive` or `recursive=False`.
Hidden files and directories are left out. Links to directories are not followed, but listed in
`skipped_links`. Other files are counted per extension in `skipped_files`, so that you notice, for
example, `.m4a` files, which libsndfile can't read.
