"""Five participant folds of the prepared MHEALTH data (prereg/analysis_plan.md, S5).

Fold k tests participants (2k-1, 2k), validates on the next pair cyclically and trains on the
other six. Windows and features are exactly those of data/mhealth_v2.pkl.

    python -m scripts.prepare_mhealth_folds --data data/mhealth_v2.pkl --out data/derived
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from mosaic_v2.data import digest

PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/mhealth_v2.pkl")
    parser.add_argument("--out", default="data/derived")
    args = parser.parse_args()
    with Path(args.data).open("rb") as handle:
        raw = pickle.load(handle)
    keys = list(raw["train"].keys())
    pooled = {key: np.concatenate([np.asarray(raw[s][key]) for s in ("train", "valid", "test")]) for key in keys}
    person = np.array([int(str(x)[-4:]) for x in pooled["speaker_id"]])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source_sha256": digest(args.data), "folds": {}}
    for k, test in enumerate(PAIRS, start=1):
        valid = PAIRS[k % len(PAIRS)]
        roles = {"test": set(test), "valid": set(valid)}
        roles["train"] = set(range(1, 11)) - roles["test"] - roles["valid"]
        fold = {name: {key: pooled[key][np.isin(person, sorted(people))] for key in keys}
                for name, people in roles.items()}
        path = out / f"mhealth_fold{k}.pkl"
        with path.open("wb") as handle:
            pickle.dump(fold, handle, protocol=4)
        manifest["folds"][k] = {"test": list(test), "valid": list(valid), "train": sorted(roles["train"]),
                                "sha256": digest(path), "counts": {n: int(len(v["labels"])) for n, v in fold.items()}}
    (out / "mhealth_folds.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
