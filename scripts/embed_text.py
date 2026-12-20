"""Encode clip transcripts with a frozen RoBERTa sentiment model (prereg/analysis_plan.md, S2/S4).

Outputs an .npz with, per clip id of the feature file: the mean last-layer token embedding
(768-d) used as the anchor input, and the zero-shot P(pos) / (P(pos) + P(neg)) used by the
independent-proxy adversary. Transcripts are matched to feature-file clips by (video, segment)
and the sentiment label must agree to 1e-3; fewer than 99% matches aborts.

    python -m scripts.embed_text --features data/mosi_raw.pkl \
        --transcripts data/external/transcripts/mosi_label.csv --out data/derived/mosi_roberta.npz
"""

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from mosaic_v2.data import digest

MODEL = Path("data/external/roberta_sentiment")


def feature_clips(path):
    with Path(path).open("rb") as handle:
        raw = pickle.load(handle)
    ids, labels = [], []
    for split in ("train", "valid", "test"):
        part = raw[split]
        ids.extend(str(np.asarray(x).reshape(-1)[0]) for x in part["id"])
        labels.extend(np.asarray(part["labels"]).reshape(len(part["id"]), -1)[:, 0].tolist())
    return np.array(ids), np.array(labels, dtype=np.float64)


def match(ids, labels, table):
    parsed = [re.fullmatch(r"(.+)\[(\d+)\]", clip) for clip in ids]
    if any(p is None for p in parsed):
        raise ValueError("Expected VIDEO[segment] clip identifiers.")
    lookup = {(str(r.video_id), int(r.clip_id)): (str(r.text), float(r.label)) for r in table.itertuples()}
    best = None
    for offset in (0, 1):
        texts, agree = [], 0
        for p, label in zip(parsed, labels):
            found = lookup.get((p.group(1), int(p.group(2)) + offset))
            ok = found is not None and abs(found[1] - label) < 1e-3
            agree += ok
            texts.append(found[0] if ok else None)
        if best is None or agree > best[0]:
            best = (agree, offset, texts)
    agree, offset, texts = best
    return texts, agree, offset


@torch.no_grad()
def encode(texts, threads):
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    order = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    neg, pos = order["negative"], order["positive"]
    embeddings, probabilities = [], []
    for start in range(0, len(texts), 32):
        chunk = [t.lower() for t in texts[start:start + 32]]
        batch = tokenizer(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt")
        out = model(**batch, output_hidden_states=True)
        mask = batch["attention_mask"].unsqueeze(-1).float()
        hidden = out.hidden_states[-1]
        embeddings.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())
        p = out.logits.softmax(-1)
        probabilities.append((p[:, pos] / (p[:, pos] + p[:, neg])).numpy())
        if start % 3200 == 0:
            print(f"encoded {start + len(chunk)} / {len(texts)}", flush=True)
    return np.concatenate(embeddings).astype(np.float32), np.concatenate(probabilities).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--transcripts", help="label.csv with video_id, clip_id, text, label")
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    ids, labels = feature_clips(args.features)
    texts, agree, offset = match(ids, labels, pd.read_csv(args.transcripts))
    share = agree / len(ids)
    print(f"matched {agree}/{len(ids)} clips ({share:.4f}) with segment offset {offset}", flush=True)
    if share < 0.99:
        raise SystemExit("Fewer than 99% of clips matched; setting abandoned per the analysis plan.")
    keep = np.array([t is not None for t in texts])
    embedding, p_positive = encode([t for t in texts if t is not None], args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=ids[keep], embedding=embedding, p_positive=p_positive)
    report = {"features_sha256": digest(args.features), "transcripts_sha256": digest(args.transcripts),
              "model_sha256": digest(MODEL / "pytorch_model.bin"), "clips": int(len(ids)),
              "matched": int(agree), "segment_offset": offset, "lowercased": True, "max_tokens": 128}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
