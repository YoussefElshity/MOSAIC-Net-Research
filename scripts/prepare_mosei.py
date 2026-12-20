"""Convert the MMSA CMU-MOSEI aligned_50.pkl to the loader's MultiBench-style layout (S3/S4).

* Keeps the official train/valid/test folds and the aligned COVAREP (74) and Facet (35) sequences
  as float32. The MMSA text sequence is 768-d frozen BERT-base output, not word-aligned GloVe, so
  the loader's text input becomes a one-dimensional indicator of word-aligned steps (audio or video
  non-zero) and the sentence embedding (mean of the BERT features over the attention mask) is
  saved separately as mosei_bert.npz for the anchor reference swap (analysis plan, deviations).
* Clip identifiers become VIDEO[segment]. The loader groups clips by an 11-character video token,
  so YouTube ids are kept as they are and any other video id is replaced by an 11-character
  base64url SHA-1 token; the mapping is saved.
* Writes the transcripts as a label.csv-style table for scripts/embed_text.py.

    python -m scripts.prepare_mosei --source data/external/mosei_hf/aligned_50.pkl --out data/derived
"""

import argparse
import base64
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mosaic_v2.data import digest


def token(video):
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", video):
        return video
    return base64.urlsafe_b64encode(hashlib.sha1(video.encode()).digest()).decode()[:11]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="data/derived")
    args = parser.parse_args()
    with Path(args.source).open("rb") as handle:
        raw = pickle.load(handle)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    converted, transcripts, mapping, shapes, sentence, all_ids = {}, [], {}, {}, [], []
    for split in ("train", "valid", "test"):
        part = raw[split]
        shapes[split] = {k: list(np.shape(v)) for k, v in part.items() if hasattr(v, "shape")}
        bert = np.asarray(part["text"], dtype=np.float32)
        attention = np.asarray(part["text_bert"])[:, 1, :].astype(np.float32)
        if bert.shape[-1] != 768 or attention.shape != bert.shape[:2]:
            raise ValueError(f"Unexpected BERT features {bert.shape} / mask {attention.shape}.")
        sentence.append((bert * attention[..., None]).sum(1) / attention.sum(1, keepdims=True).clip(min=1))
        audio = np.asarray(part["audio"], dtype=np.float32)
        vision = np.asarray(part["vision"], dtype=np.float32)
        word = ((np.abs(audio).sum(-1) > 0) | (np.abs(vision).sum(-1) > 0)).astype(np.float32)[..., None]
        ids = []
        for clip in part["id"]:
            video, segment = str(clip).split("$_$")
            mapping.setdefault(token(video), video)
            if mapping[token(video)] != video:
                raise ValueError(f"Token collision for {video}.")
            ids.append(f"{token(video)}[{segment}]")
        labels = np.asarray(part["regression_labels"], dtype=np.float32).reshape(-1, 1, 1)
        converted[split] = {"text": word, "audio": audio, "vision": vision, "labels": labels, "id": np.array(ids)}
        all_ids.extend(ids)
        for clip, words, label in zip(ids, part["raw_text"], labels.ravel()):
            video, segment = re.fullmatch(r"(.+)\[(.+)\]", clip).groups()
            transcripts.append({"video_id": video, "clip_id": segment, "text": str(words),
                                "label": float(label), "mode": split})
    features = out / "mosei_aligned.pkl"
    with features.open("wb") as handle:
        pickle.dump(converted, handle, protocol=4)
    embedding = np.concatenate(sentence).astype(np.float32)
    np.savez_compressed(out / "mosei_bert.npz", ids=np.array(all_ids), embedding=embedding,
                        p_positive=np.full(len(all_ids), np.nan))
    table = pd.DataFrame(transcripts)
    table.to_csv(out / "mosei_transcripts.csv", index=False)
    report = {"source_sha256": digest(args.source), "features_sha256": digest(features),
              "clips": {s: int(len(converted[s]["id"])) for s in converted}, "source_shapes": shapes,
              "re_encoded_videos": sum(1 for k, v in mapping.items() if k != v)}
    (out / "mosei_aligned.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "mosei_video_tokens.json").write_text(json.dumps(mapping, indent=0) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
