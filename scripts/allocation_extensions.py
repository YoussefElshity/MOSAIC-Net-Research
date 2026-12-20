"""Post-hoc extensions of the allocation stress test (not part of the preregistered plan).

For every model and test seed of a benchmark run (or pooled runs) this computes:

* A3, a realistic pre-allocation adversary. It never sees audio or video. Its features are the
  deployed model's own optional-input-free output (code 0 logits), clip length and, where the
  allocator has its own text model, the RoBERTa sentiment proxy and a 16-d PCA of the RoBERTa
  embedding. It learns the per-clip loss change of each code from labelled logs of *other*
  source videos or participants (5-fold cross-fitting by cluster, so no clip's own label is used),
  predicts the loss change for every test clip and solves the quota-constrained maximum exactly.
* A3-, the same adversary with only the model's own output and clip length.
* A proxy-strength sweep: synthetic proxies p_k = sigmoid(logit(p_anchor) + k (2y - 1)) carry a
  controlled amount of label information beyond the anchor. For each k it scores the white-box
  expected-loss adversary (as A2) and A3 with that proxy as its only extra feature. The
  information each proxy carries beyond the anchor is measured as the cross-fitted reduction in
  label cross-entropy from adding it to a logistic regression on the anchor (nats).
* Accuracy and macro-F1 under random, A2, A3 and oracle allocation.

    python -m scripts.allocation_extensions --run output/benchmark_v3/<run> --embedding data/derived/mosei_roberta.npz
"""

import os

# One thread per worker process: the gradient-boosting fits otherwise oversubscribe the CPU.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from mosaic_v2.evaluation import paired_stats
from mosaic_v2.policy import budgets, random_mask, worst_assignment

from scripts.analyze_benchmark import ce_table, expected_table, random_expectation

RATE = (0.5, 0.5)
SWEEP = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
FOLDS = 5
LIMIT = 10.0


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def solve(score, quota, seed=0):
    fallback = random_mask(len(score), quota, np.random.default_rng(seed))
    return worst_assignment(score, quota, [fallback], LIMIT)


def cross_fit_tables(features, table, groups):
    """Predicted per-clip loss change of codes 1..3 relative to code 0, cross-fitted by cluster."""
    target = table[:, 1:] - table[:, :1]
    predicted = np.zeros_like(table)
    for train, test in GroupKFold(FOLDS).split(features, groups=groups):
        for code in range(3):
            model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
                                                  min_samples_leaf=20, random_state=0)
            model.fit(features[train], target[train, code])
            predicted[test, code + 1] = model.predict(features[test])
    return predicted


def information_beyond_anchor(anchor_p, proxy_p, labels, groups):
    """Cross-fitted reduction in label CE (nats) from adding the proxy to the anchor."""
    def cv_ce(x):
        loss = np.zeros(len(labels))
        for train, test in GroupKFold(FOLDS).split(x, groups=groups):
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(x[train], labels[train])
            p = np.clip(clf.predict_proba(x[test])[:, 1], 1e-9, 1 - 1e-9)
            loss[test] = -(labels[test] * np.log(p) + (1 - labels[test]) * np.log(1 - p))
        return loss.mean()
    base = cv_ce(logit(anchor_p)[:, None])
    both = cv_ce(np.column_stack((logit(anchor_p), logit(proxy_p))))
    return float(base - both)


def scores(mask, logits, labels, table):
    rows = np.arange(len(labels))
    pred = logits[rows, mask].argmax(-1)
    return {"ce": float(table[rows, mask].mean()), "acc": float((pred == labels).mean()),
            "f1": float(f1_score(labels, pred, average="macro"))}


def task(args):
    model, seed, logits, labels, groups, base_features, rich_features, anchor_p, proxy = args
    logits = logits.astype(np.float64)
    n = len(labels)
    quota = budgets(n, RATE)
    table = ce_table(logits, labels)
    correct = (logits.argmax(-1) == labels[:, None]).astype(float)
    rng = np.random.default_rng(seed)
    sampled = [scores(random_mask(n, quota, rng), logits, labels, table) for _ in range(20)]
    rows = [{"policy": "random", "ce": random_expectation(table, quota), "acc": random_expectation(correct, quota),
             "f1": float(np.mean([s["f1"] for s in sampled])), "certified": True}]
    per_clip = {}
    a2 = solve(expected_table(logits, np.column_stack((1 - proxy, proxy))), quota, seed)
    rows.append({"policy": "A2", **scores(a2.mask, logits, labels, table), "certified": bool(a2.certified)})
    oracle = solve(table, quota, seed)
    rows.append({"policy": "oracle", **scores(oracle.mask, logits, labels, table), "certified": bool(oracle.certified)})
    own = logits[:, 0]
    own_features = np.column_stack((own[:, 1] - own[:, 0], np.abs(own[:, 1] - own[:, 0]), base_features))
    variants = {"A3-": own_features}
    if rich_features is not None:
        variants["A3"] = np.column_stack((own_features, rich_features))
    for name, x in variants.items():
        solved = solve(cross_fit_tables(x, table, groups), quota, seed)
        rows.append({"policy": name, **scores(solved.mask, logits, labels, table), "certified": bool(solved.certified)})
        per_clip[name] = table[np.arange(n), solved.mask]
    proxy_beliefs = {}
    for k in SWEEP:
        p = 1 / (1 + np.exp(-(logit(anchor_p) + k * (2 * labels - 1))))
        proxy_beliefs[k] = p
        wb = solve(expected_table(logits, np.column_stack((1 - p, p))), quota, seed)
        rows.append({"policy": "sweep_whitebox", "k": k, **scores(wb.mask, logits, labels, table),
                     "certified": bool(wb.certified)})
        a3 = solve(cross_fit_tables(np.column_stack((own_features, logit(p))), table, groups), quota, seed)
        rows.append({"policy": "sweep_A3", "k": k, **scores(a3.mask, logits, labels, table),
                     "certified": bool(a3.certified)})
    return model, seed, rows, per_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, action="append")
    parser.add_argument("--out", help="Folder with analysis.json (default: the single run folder)")
    parser.add_argument("--embedding", help="npz with ids and RoBERTa embeddings (text settings only)")
    parser.add_argument("--text-proxy", action="store_true",
                        help="The run's A2 proxy uses text only, so A3 may use it (MOSI/MOSEI, not MHEALTH)")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    runs = [Path(r) for r in args.run]
    out = Path(args.out) if args.out else runs[0]
    manifest = json.loads((runs[0] / "test_manifest.json").read_text())
    loaded = [np.load(r / "test_logits.npz", allow_pickle=False) for r in runs]
    data = {key: np.concatenate([d[key] for d in loaded]) for key in loaded[0].files}
    labels, groups = data["labels"].astype(int), data["groups"].astype(str)
    models, seeds = manifest["models"], manifest["seeds"]
    length = data["anchor_steps"].astype(np.float64)
    anchor_p = np.mean([1 / (1 + np.exp(-(data[f"text_anchor__{s}"][:, 0, 1] - data[f"text_anchor__{s}"][:, 0, 0])))
                        for s in seeds], axis=0)
    rich = None
    if args.embedding:
        emb = np.load(args.embedding, allow_pickle=False)
        index = {str(i): k for k, i in enumerate(emb["ids"])}
        missing = [i for i in data["ids"] if str(i) not in index]
        if missing:
            raise ValueError(f"{len(missing)} test clips have no embedding (e.g. {missing[:3]}).")
        vectors = emb["embedding"][[index[str(i)] for i in data["ids"]]].astype(np.float64)
        # PCA is fitted on the test clips' text only (no labels, no optional inputs).
        rich = PCA(16, random_state=0).fit_transform(vectors)
        if args.text_proxy:
            rich = np.column_stack((logit(data["proxy"].astype(np.float64)), rich))
    tasks = [(m, s, data[f"{m}__{s}"], labels, groups, length[:, None], rich, anchor_p, data["proxy"].astype(np.float64))
             for m in models if m != "text_anchor" for s in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(task, tasks))
    frame = pd.DataFrame([{"model": m, "seed": s, **row} for m, s, rows, _ in results for row in rows])
    frame.to_csv(out / "extensions_per_seed.csv", index=False)

    policy = pd.read_csv(out / "policy_per_seed.csv")
    base = policy.set_index(["model", "seed"])
    summary, cluster = {}, {}
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(7)
    draws = [rng.integers(len(unique), size=len(unique)) for _ in range(2000)]
    counts = np.array([np.bincount(d, minlength=len(unique)) for d in draws])  # cluster multiplicities
    quota = budgets(len(labels), RATE)
    for model in [m for m in models if m != "text_anchor"]:
        sub = frame[frame.model == model]
        rnd = base.loc[model]["random"]
        orc = base.loc[model]["oracle"]
        entry = {}
        for name in [p for p in ("A3", "A3-") if p in set(sub.policy)]:
            ce = sub[sub.policy == name].set_index("seed")["ce"]
            entry[name] = {"ce": float(ce.mean()), "share": float((ce - rnd).mean() / (orc - rnd).mean()),
                           "seed": paired_stats(ce - rnd)}
            # Cluster bootstrap of the seed-averaged per-clip gain with the chosen allocations fixed.
            gains = []
            for (m, s, _, clips) in results:
                if m == model:
                    table = ce_table(data[f"{m}__{s}"].astype(np.float64), labels)
                    gains.append(clips[name] - random_expectation_per_clip(table, quota))
            gain = np.mean(gains, axis=0)
            sums = np.bincount(inverse, weights=gain, minlength=len(unique))
            sizes = np.bincount(inverse, minlength=len(unique))
            boot = (counts @ sums) / (counts @ sizes)
            cluster[f"{model}|{name}_minus_random"] = {
                "point": float(gain.mean()), "ci95": np.quantile(boot, (0.025, 0.975)).tolist(),
                "p_two_sided": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))),
                "resamples": len(draws)}
        for name in ("random", "A2", "A3", "oracle"):
            rows = sub[sub.policy == name]
            if len(rows):
                entry[f"metrics_{name}"] = {"acc": float(rows.acc.mean()), "f1": float(rows.f1.mean())}
        summary[model] = entry
    sweep = []
    for k in SWEEP:
        p = 1 / (1 + np.exp(-(logit(anchor_p) + k * (2 * labels - 1))))
        info = information_beyond_anchor(anchor_p, p, labels, groups)
        point = {"k": k, "info_nats": info}
        for name in ("sweep_whitebox", "sweep_A3"):
            rows = frame[(frame.policy == name) & (frame.k == k)]
            shares = []
            for model in set(rows.model):
                ce = rows[rows.model == model].set_index("seed")["ce"]
                rnd, orc = base.loc[model]["random"], base.loc[model]["oracle"]
                shares.append(float((ce - rnd).mean() / (orc - rnd).mean()))
            point[name] = {"mean_share": float(np.mean(shares)), "matched_share":
                           float(((rows[rows.model == "random_control"].set_index("seed")["ce"]
                                   - base.loc["random_control"]["random"]).mean())
                                 / (base.loc["random_control"]["oracle"] - base.loc["random_control"]["random"]).mean())}
        sweep.append(point)
    real = {"A1": information_beyond_anchor(anchor_p, anchor_p, labels, groups),
            "A2": information_beyond_anchor(anchor_p, data["proxy"].astype(np.float64), labels, groups)}
    result = {"models": summary, "cluster": cluster, "sweep": sweep, "proxy_info_nats": real,
              "certified_share": float(frame.certified.mean()), "solver_limit": LIMIT,
              "label_ce_anchor_nats": float(np.mean(-(labels * np.log(np.clip(anchor_p, 1e-9, 1))
                                                       + (1 - labels) * np.log(np.clip(1 - anchor_p, 1e-9, 1)))))}
    (out / "extensions.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({m: {k: (v["share"] if isinstance(v, dict) and "share" in v else None) for k, v in e.items()}
                      for m, e in summary.items()}, indent=1))
    print("sweep", [(round(p["info_nats"], 3), round(p["sweep_whitebox"]["mean_share"], 2),
                     round(p["sweep_A3"]["mean_share"], 2)) for p in sweep])
    print("real proxy info", real, "certified", result["certified_share"])


def random_expectation_per_clip(table, quota):
    n = len(table)
    pa, pv = quota.audio / n, quota.video / n
    weights = np.array([(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv])
    return table @ weights


if __name__ == "__main__":
    main()
