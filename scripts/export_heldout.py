"""Export held-out logits and a family of real proxies for one benchmark run (no refitting).

Reloads every saved model of a finished run (selection.json and baseline_selection.json must exist;
checkpoints are matched by identity, so nothing is retrained) and writes heldout.npz with:

* logits of every model and test seed on the calibration and validation splits ("logs" from which a
  pre-allocation adversary can learn; neither split is used for gradient updates),
* labels, groups, ids and clip lengths of those clips,
* real proxies of different strength for the held-out and test clips. Every learned proxy is a
  logistic regression fitted on the fit split only:
    MOSI / MOSEI  zero-shot RoBERTa sentiment, LR on mean GloVe (MOSI), LR on mean BERT (MOSEI),
                  LR on the RoBERTa embedding, LR on both text representations;
    MHEALTH       LR on chest, chest+ankle, chest+arm and all sensors.

    python -m scripts.export_heldout --config ... --data ... [--folds ...] [--reference ...] \
        --proxy <npz|logistic> [--bert data/derived/mosei_bert.npz] [--roberta data/derived/<x>_roberta.npz]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mosaic_v2.models import Architecture
from mosaic_v2.training import collect
from scripts import benchlib as B
from scripts.run_benchmark import BenchStudy
from mosaic_v2.study import Control, from_record

HELDOUT = ("calibration", "valid")


def pooled(x, mask):
    count = mask.sum(1, keepdims=True).clip(min=1)
    avg = x.sum(1) / count
    return avg, np.sqrt(np.maximum(0, (x * x).sum(1) / count - avg * avg))


def by_id(table, ids):
    index = {str(c): i for i, c in enumerate(table["ids"])}
    return table["embedding"][np.array([index[str(c)] for c in ids])]


def proxy_family(splits, args):
    """{name: {split: p_positive}} for the held-out and test splits."""
    names = (*HELDOUT, "test")
    feats = {}
    if args.proxy == "logistic":
        def sensors(split, which):
            parts = []
            for k in which:
                parts += list(pooled(split.features[k], split.steps[k]))
            return np.concatenate(parts, 1)
        feats = {"chest": (0,), "chest+ankle": (0, 1), "chest+arm": (0, 2), "all sensors": (0, 1, 2)}
        builders = {name: (lambda s, w=which: sensors(s, w)) for name, which in feats.items()}
    else:
        roberta = B.load_reference(args.roberta)
        builders = {"RoBERTa LR": lambda s: by_id(roberta, s.ids)}
        if args.bert:
            bert = B.load_reference(args.bert)
            builders["BERT LR"] = lambda s: by_id(bert, s.ids)
            builders["BERT+RoBERTa LR"] = lambda s: np.concatenate((by_id(bert, s.ids), by_id(roberta, s.ids)), 1)
        else:
            builders["GloVe LR"] = lambda s: pooled(s.features[0], s.steps[0])[0]
            builders["GloVe+RoBERTa LR"] = lambda s: np.concatenate(
                (pooled(s.features[0], s.steps[0])[0], by_id(roberta, s.ids)), 1)
    out = {}
    fit = splits["fit"]
    for name, build in builders.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
        model.fit(build(fit), fit.labels)
        out[name] = {s: model.predict_proba(build(splits[s]))[:, 1] for s in names}
    if args.proxy != "logistic":
        zs = B.load_reference(args.proxy)
        out["zero-shot RoBERTa"] = {s: B.proxy_for(splits[s], zs) for s in names}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--folds")
    parser.add_argument("--reference")
    parser.add_argument("--proxy", required=True)
    parser.add_argument("--roberta", help="RoBERTa embeddings npz (text settings)")
    parser.add_argument("--bert", help="BERT embeddings npz (MOSEI)")
    parser.add_argument("--output", default="output/benchmark_v3")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    reference = B.load_reference(args.reference) if args.reference else None
    study = BenchStudy(config, args.data, args.output, args.folds, [], "cpu", reference)
    if not (study.run / "test_logits.npz").exists():
        raise FileNotFoundError(f"{study.run} has no finished test run.")
    selection = json.loads((study.run / "selection.json").read_text())
    choices = json.loads((study.run / "baseline_selection.json").read_text())
    arch = Architecture(**selection["selected_architecture"])
    control = Control(**selection["selected_controller"])
    robust = from_record(selection["selected_robust"], "v2_robust")
    base = study.experiments(arch, control, robust, {}, [], confirm=True)
    held = {s: study.splits[s] for s in HELDOUT}
    stored = {}
    saved = np.load(study.run / "test_logits.npz")
    worst = 0.0
    before = len(list(study.checkpoints.glob("*.pt")))
    for seed in config["final_seeds"]:
        anchor = study.anchor(seed)
        fitted = [("text_anchor", anchor)] + [(exp.name, study.model(exp, seed, anchor)) for exp in base]
        fitted += [(f"{m}_tuned", study.extra(m, Architecture(**c["architecture"]), seed, anchor,
                                              c["learning_rate"], c["weight"])) for m, c in choices.items()]
        for name, model in fitted:
            parts = [collect(model.model, held[s], study.device, study.cfg.batch, model.controller)
                     ["logits"].numpy() for s in HELDOUT]
            stored[f"{name}__{seed}"] = np.concatenate(parts).astype(np.float32)
            if seed == config["final_seeds"][0]:
                again = collect(model.model, study.splits["test"], study.device, study.cfg.batch,
                                model.controller)["logits"].numpy()
                worst = max(worst, float(np.abs(again - saved[f"{name}__{seed}"]).max()))
        print(f"seed {seed} exported", flush=True)
    if worst > 1e-4:
        raise RuntimeError(f"Reloaded models do not reproduce the saved test logits (max diff {worst:.2e}).")
    print(f"reloaded models reproduce saved test logits (max abs diff {worst:.1e})", flush=True)
    after = len(list(study.checkpoints.glob("*.pt")))
    if after != before:
        raise RuntimeError(f"{after - before} checkpoints were refitted; the export must only reload.")
    proxies = proxy_family(study.splits, args)
    cat = lambda f: np.concatenate([f(held[s]) for s in HELDOUT])  # noqa: E731
    np.savez_compressed(
        study.run / "heldout.npz", labels=cat(lambda s: s.labels), groups=cat(lambda s: s.groups),
        ids=cat(lambda s: s.ids), anchor_steps=cat(lambda s: s.steps[0].sum(1)),
        proxy_names=np.array(list(proxies)),
        **{f"proxy_heldout__{i}": np.concatenate([p[s] for s in HELDOUT]) for i, p in enumerate(proxies.values())},
        **{f"proxy_test__{i}": p["test"] for i, p in enumerate(proxies.values())}, **stored)
    print(f"Wrote {study.run / 'heldout.npz'}: {len(cat(lambda s: s.labels))} held-out clips, "
          f"proxies {list(proxies)}", flush=True)


if __name__ == "__main__":
    main()
