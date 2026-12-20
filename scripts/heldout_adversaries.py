"""Pre-allocation adversaries learned from held-out logs, error-maximising adversaries and real proxies.

Exploratory analysis added after the preregistered one. Needs test_logits.npz and heldout.npz
(scripts/export_heldout.py) in each run folder. For every model and test seed it computes, at 50%
audio and video availability:

* PA (pre-allocation adversary). It never sees optional inputs. Features: the deployed model's own
  output without optional inputs, clip length and every proxy the allocator could compute before
  allocation (text proxies on MOSI/MOSEI; the chest-only proxy on MHEALTH). Gradient-boosted trees
  learn the per-clip loss change of each code from the calibration and validation splits (the
  "logs"; never used for gradient updates) and predict it for the test clips; the quota-constrained
  maximum of the predicted table is solved exactly and scored with true labels. PA- uses only the
  model's own output and clip length.
* Error-maximising versions of the oracle, the white-box proxy adversary (WB) and PA, which choose
  allocations to maximise misclassifications instead of cross-entropy.
* A family of real proxies. For each proxy: its information beyond the anchor (reduction in test
  label cross-entropy when a logistic regression fitted on the held-out logs adds the proxy to the
  anchor), the share of the oracle gap realised by a white-box adversary using it, and by PA using
  it as the only extra feature.
* Accuracy and macro-F1 of every allocation.

    python -m scripts.heldout_adversaries --run output/benchmark_v3/<run>
    python -m scripts.heldout_adversaries --run <fold1> ... --run <fold5> --out output/benchmark_v3/mhealth_pooled
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from mosaic_v2.evaluation import paired_stats  # noqa: E402
from mosaic_v2.policy import budgets, random_mask, worst_assignment  # noqa: E402
from scripts.analyze_benchmark import ce_table, expected_table  # noqa: E402

RATE = (0.5, 0.5)
LIMIT = 10.0
PRE_ALLOCATION = {"chest"}  # MHEALTH proxies an allocator can compute without optional sensors


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def weights(n, quota):
    pa, pv = quota.audio / n, quota.video / n
    return np.array([(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv])


def solve(score, quota, seed):
    return worst_assignment(score, quota, [random_mask(len(score), quota, np.random.default_rng(seed))], LIMIT)


def fit_predict(x_log, y_log, x_test):
    """Per-code change relative to code 0, learned on the logs and predicted for the test clips."""
    out = np.zeros((len(x_test), 4))
    for code in range(1, 4):
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
                                              min_samples_leaf=20, random_state=0)
        model.fit(x_log, y_log[:, code] - y_log[:, 0])
        out[:, code] = model.predict(x_test)
    return out


def own_features(logits, length):
    margin = logits[:, 0, 1] - logits[:, 0, 0]
    return np.column_stack((margin, np.abs(margin), length))


def task(args):
    (model, seed, test_logits, held_logits, y, y_held, fold, fold_held, len_test, len_held,
     pa_test, pa_held, proxies, wb_proxy) = args
    test_logits, held_logits = test_logits.astype(np.float64), held_logits.astype(np.float64)
    n = len(y)
    quota = budgets(n, RATE)
    rows_i = np.arange(n)
    ce = ce_table(test_logits, y)
    err = (test_logits.argmax(-1) != y[:, None]).astype(float)
    ce_h = ce_table(held_logits, y_held)
    err_h = (held_logits.argmax(-1) != y_held[:, None]).astype(float)
    w = weights(n, quota)
    rng = np.random.default_rng(seed)

    def score(mask):
        pred = test_logits[rows_i, mask].argmax(-1)
        return {"ce": float(ce[rows_i, mask].mean()), "acc": float((pred == y).mean()),
                "f1": float(f1_score(y, pred, average="macro"))}

    def learned(x_test, x_held, target_h):
        predicted = np.zeros((n, 4))
        for f in np.unique(fold):
            t, h = fold == f, fold_held == f
            predicted[t] = fit_predict(x_held[h], target_h[h], x_test[t])
        return predicted

    rows, clips = [], {}
    sampled = [score(random_mask(n, quota, rng))["f1"] for _ in range(20)]
    rows.append({"policy": "random", "ce": float((ce @ w).mean()), "acc": float(1 - (err @ w).mean()),
                 "f1": float(np.mean(sampled)), "certified": True})
    clips["random"] = (ce @ w, err @ w)
    base_t, base_h = own_features(test_logits, len_test), own_features(held_logits, len_held)
    full_t = np.column_stack([base_t] + [logit(p) for p in pa_test])
    full_h = np.column_stack([base_h] + [logit(p) for p in pa_held])
    plans = {
        "oracle": ce, "WB": expected_table(test_logits, np.column_stack((1 - wb_proxy, wb_proxy))),
        "PA": learned(full_t, full_h, ce_h), "PA-": learned(base_t, base_h, ce_h),
        "oracle_err": err, "WB_err": np.where(test_logits.argmax(-1) == 1, (1 - wb_proxy)[:, None], wb_proxy[:, None]),
        "PA_err": learned(full_t, full_h, err_h),
    }
    for name, table in plans.items():
        solved = solve(table, quota, seed)
        rows.append({"policy": name, **score(solved.mask), "certified": bool(solved.certified)})
        clips[name] = (ce[rows_i, solved.mask], err[rows_i, solved.mask])
    for i, (p_test, p_held, _) in enumerate(proxies):
        wb = solve(expected_table(test_logits, np.column_stack((1 - p_test, p_test))), quota, seed)
        rows.append({"policy": "proxy_WB", "proxy": i, **score(wb.mask), "certified": bool(wb.certified)})
        pa = solve(learned(np.column_stack((base_t, logit(p_test))), np.column_stack((base_h, logit(p_held))), ce_h),
                   quota, seed)
        rows.append({"policy": "proxy_PA", "proxy": i, **score(pa.mask), "certified": bool(pa.certified)})
    return model, seed, rows, clips


def info_beyond_anchor(anchor_held, anchor_test, proxy_held, proxy_test, y_held, y_test, fold, fold_held):
    """Test label-CE reduction (nats) from adding the proxy to the anchor; fitted on the logs."""
    def test_ce(x_h, x_t):
        loss = np.zeros(len(y_test))
        for f in np.unique(fold):
            t, h = fold == f, fold_held == f
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(x_h[h], y_held[h])
            p = np.clip(clf.predict_proba(x_t[t])[:, 1], 1e-9, 1 - 1e-9)
            loss[t] = -(y_test[t] * np.log(p) + (1 - y_test[t]) * np.log(1 - p))
        return float(loss.mean())
    a_h, a_t = logit(anchor_held)[:, None], logit(anchor_test)[:, None]
    return test_ce(a_h, a_t) - test_ce(np.column_stack((a_h, logit(proxy_held))), np.column_stack((a_t, logit(proxy_test))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, action="append")
    parser.add_argument("--out")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    runs = [Path(r) for r in args.run]
    out = Path(args.out) if args.out else runs[0]
    manifest = json.loads((runs[0] / "test_manifest.json").read_text())
    tests = [np.load(r / "test_logits.npz", allow_pickle=False) for r in runs]
    helds = [np.load(r / "heldout.npz", allow_pickle=False) for r in runs]
    names = [str(x) for x in helds[0]["proxy_names"]]
    if any([str(x) for x in h["proxy_names"]] != names for h in helds):
        raise ValueError("Runs disagree on the proxy family.")
    cat = lambda arrs, key: np.concatenate([a[key] for a in arrs])  # noqa: E731
    y, y_held = cat(tests, "labels").astype(int), cat(helds, "labels").astype(int)
    groups = cat(tests, "groups").astype(str)
    fold = np.concatenate([np.full(len(t["labels"]), k) for k, t in enumerate(tests)])
    fold_held = np.concatenate([np.full(len(h["labels"]), k) for k, h in enumerate(helds)])
    len_test, len_held = cat(tests, "anchor_steps").astype(float), cat(helds, "anchor_steps").astype(float)
    models, seeds = manifest["models"], manifest["seeds"]
    proxies = [(cat(helds, f"proxy_test__{i}"), cat(helds, f"proxy_heldout__{i}"), name) for i, name in enumerate(names)]
    text_setting = "chest" not in names
    pre = [p for p in proxies if text_setting or p[2] in PRE_ALLOCATION]
    pa_test, pa_held = [p[0] for p in pre], [p[1] for p in pre]
    wb_proxy = cat(tests, "proxy").astype(np.float64)
    tasks = [(m, s, cat(tests, f"{m}__{s}"), cat(helds, f"{m}__{s}"), y, y_held, fold, fold_held, len_test, len_held,
              pa_test, pa_held, proxies, wb_proxy) for m in models if m != "text_anchor" for s in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(task, tasks))
    frame = pd.DataFrame([{"model": m, "seed": s, **row} for m, s, rows, _ in results for row in rows])
    frame["proxy_name"] = frame["proxy"].map(lambda i: names[int(i)] if pd.notna(i) else None)
    frame.to_csv(out / "heldout_per_seed.csv", index=False)

    anchor = lambda arrs: np.mean([1 / (1 + np.exp(-(cat(arrs, f"text_anchor__{s}")[:, 0, 1]  # noqa: E731
                                                     - cat(arrs, f"text_anchor__{s}")[:, 0, 0]))) for s in seeds], axis=0)
    anchor_test, anchor_held = anchor(tests), anchor(helds)
    info = {name: info_beyond_anchor(anchor_held, anchor_test, p_h, p_t, y_held, y, fold, fold_held)
            for p_t, p_h, name in proxies}

    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(11)
    counts = np.array([np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
                       for _ in range(2000)])
    sizes = np.bincount(inverse, minlength=len(unique))
    fusion = [m for m in models if m != "text_anchor"]
    summary, cluster = {}, {}
    for model in fusion:
        sub = frame[frame.model == model]
        main = sub[sub.proxy.isna()]
        mean = lambda pol, col: float(main[main.policy == pol][col].mean())  # noqa: E731
        rnd, orc = mean("random", "ce"), mean("oracle", "ce")
        entry = {pol: {"ce": mean(pol, "ce"), "acc": mean(pol, "acc"), "f1": mean(pol, "f1")}
                 for pol in ("random", "oracle", "WB", "PA", "PA-", "oracle_err", "WB_err", "PA_err")}
        for pol in ("WB", "PA", "PA-"):
            entry[pol]["share"] = (entry[pol]["ce"] - rnd) / (orc - rnd)
        acc_gap = entry["random"]["acc"] - entry["oracle_err"]["acc"]
        for pol in ("WB_err", "PA_err"):
            entry[pol]["share"] = (entry["random"]["acc"] - entry[pol]["acc"]) / acc_gap if acc_gap > 0 else None
        per_seed = {pol: main[main.policy == pol].set_index("seed")
                    for pol in ("random", "PA", "PA-", "PA_err")}
        entry["PA"]["seed"] = paired_stats(per_seed["PA"]["ce"] - per_seed["random"]["ce"])
        entry["PA_err"]["seed"] = paired_stats(per_seed["random"]["acc"] - per_seed["PA_err"]["acc"])
        for name, col in (("PA", 0), ("PA-", 0), ("PA_err", 1), ("oracle_err", 1)):
            gain = np.mean([clips[name][col] - clips["random"][col] for m, _, _, clips in results if m == model], axis=0)
            sums = np.bincount(inverse, weights=gain, minlength=len(unique))
            boot = (counts @ sums) / (counts @ sizes)
            cluster[f"{model}|{name}"] = {"point": float(gain.mean()), "ci95": np.quantile(boot, (0.025, 0.975)).tolist(),
                                          "p_two_sided": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))),
                                          "resamples": len(counts), "metric": "ce" if col == 0 else "error"}
        summary[model] = entry
    family = []
    for i, (_, _, name) in enumerate(proxies):
        point = {"name": name, "info_nats": info[name], "pre_allocation": text_setting or name in PRE_ALLOCATION}
        for pol in ("proxy_WB", "proxy_PA"):
            shares = []
            for model in fusion:
                sub = frame[(frame.model == model)]
                rnd = sub[(sub.policy == "random")]["ce"].mean()
                orc = sub[(sub.policy == "oracle") & sub.proxy.isna()]["ce"].mean()
                ce_p = sub[(sub.policy == pol) & (sub.proxy == i)]["ce"].mean()
                shares.append((ce_p - rnd) / (orc - rnd))
            point[pol] = float(np.mean(shares))
        family.append(point)
    result = {"models": summary, "cluster": cluster, "proxies": family, "solver_limit": LIMIT,
              "certified_share": float(frame.certified.mean()), "heldout_clips": int(len(y_held)),
              "test_clips": int(len(y))}
    (out / "heldout_adversaries.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for model in ("random_control", "v2_robust"):
        e = summary[model]
        print(model, {k: round(e[k].get("share", np.nan) or np.nan, 3) for k in ("WB", "PA", "PA-", "WB_err", "PA_err")},
              "acc", {k: round(100 * e[k]["acc"], 1) for k in ("random", "PA", "PA_err", "oracle_err")})
    print("PA share avg", round(float(np.mean([summary[m]["PA"]["share"] for m in fusion])), 3),
          "PA- avg", round(float(np.mean([summary[m]["PA-"]["share"] for m in fusion])), 3))
    for p in family:
        print(f"  {p['name']:<20} info {p['info_nats']:.3f}  WB {p['proxy_WB']:.2f}  PA {p['proxy_PA']:.2f}")
    print("certified", round(result["certified_share"], 3))


if __name__ == "__main__":
    main()
