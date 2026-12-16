"""Convert the UCI MHEALTH archive to aligned participant-held-out windows."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import pickle
import re
import zipfile

import numpy as np


STILL = {1, 2, 3}
LOCOMOTION = {4, 5, 10, 11}
FOLDS = {"train": set(range(1, 7)), "valid": {7, 8}, "test": {9, 10}}
SENSORS = {"text": slice(0, 3), "audio": slice(5, 14), "vision": slice(14, 23)}
WINDOW = 100


def read_subjects(zipped):
    files = {int(match.group(1)): entry for entry in zipped.namelist()
             if (match := re.search(r"mHealth_subject(\d+)\.log$", entry, re.I))}
    if not files:
        archives = [name for name in zipped.namelist() if name.lower().endswith(".zip")]
        if len(archives) != 1:
            raise ValueError("Could not locate the UCI participant log files.")
        with zipfile.ZipFile(BytesIO(zipped.read(archives[0]))) as nested:
            yield from read_subjects(nested)
        return
    if set(files) != set.union(*FOLDS.values()):
        raise ValueError(f"Expected the ten official participants, got {sorted(files)}.")
    for subject, file in sorted(files.items()):
        with zipped.open(file) as raw:
            data = np.loadtxt(raw, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 24 or not np.isfinite(data).all():
            raise ValueError(f"Unexpected shape or invalid values for participant {subject}.")
        yield subject, data


def prepare(archive, output):
    records = {name: {"id": [], "speaker_id": [], "labels": [], **{key: [] for key in SENSORS}}
               for name in FOLDS}
    windows = {}
    with zipfile.ZipFile(archive) as zipped:
        for person, data in read_subjects(zipped):
            fold = next(key for key, people in FOLDS.items() if person in people)
            target = records[fold]
            group_id = f"mhealth{person:04d}"
            boundaries = np.r_[0, np.flatnonzero(data[1:, -1] != data[:-1, -1]) + 1, len(data)]
            count = 0
            for first, last in zip(boundaries[:-1], boundaries[1:]):
                activity = int(data[first, -1])
                if activity not in STILL | LOCOMOTION:
                    continue
                for start in range(first, last - WINDOW + 1, WINDOW):
                    window = data[start:start + WINDOW].reshape(50, 2, 24).mean(1)
                    for key, columns in SENSORS.items():
                        target[key].append(window[:, columns])
                    target["id"].append(f"{group_id}[{start}]")
                    target["speaker_id"].append(group_id)
                    target["labels"].append(1 if activity in LOCOMOTION else -1)
                    count += 1
            windows[str(person)] = count
    for payload in records.values():
        for key in (*SENSORS, "labels"):
            payload[key] = np.asarray(payload[key], dtype=np.float32)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(records, handle, protocol=4)
    audit = {
        "source": "Banos, Garcia and Saez (2014), UCI MHEALTH, https://doi.org/10.24432/C5TW22, CC BY 4.0",
        "task": "static activities vs locomotion", "positive_activity_ids": sorted(LOCOMOTION),
        "negative_activity_ids": sorted(STILL), "source_sample_rate_hz": 50,
        "nonoverlap_window_source_samples": WINDOW, "model_steps": 50,
        "roles": {"text": "chest accelerometer (anchor)", "audio": "left ankle", "vision": "right lower arm"},
        "participant_folds": {name: sorted(participants) for name, participants in FOLDS.items()},
        "windows_by_participant": windows,
        "counts": {name: len(block["labels"]) for name, block in records.items()},
    }
    output.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("output")
    args = parser.parse_args()
    prepare(args.archive, args.output)
