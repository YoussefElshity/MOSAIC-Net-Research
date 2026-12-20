"""Synthetic proxy-strength sweep on the same held-out logs and information measure as heldout_adversaries.

Exploratory. A synthetic proxy p_k = sigmoid(logit(anchor) + k(2y - 1) + e) is built for the held-out and test
clips from the seed-averaged anchor, with per-clip noise e ~ N(0, 1) shared across k. Without the noise
any k > 0 would reveal the label exactly given the anchor; with it, k is a signal-to-noise ratio. For each k it reports the proxy's information beyond the anchor
(heldout_adversaries.info_beyond_anchor), and the share of the oracle gap realised by a white-box adversary
using p_k and by a pre-allocation adversary whose only extra feature is logit(p_k), learned from the logs.

    python -m scripts.heldout_sweep --run <run> [--run ...] [--out <dir>]
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from mosaic_v2.policy import budgets  # noqa: E402
from scripts.analyze_benchmark import ce_table, expected_table  # noqa: E402
from scripts.heldout_adversaries import (RATE, fit_predict, info_beyond_anchor, logit, own_features,  # noqa: E402
                                         solve, weights)

STRENGTHS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def synthetic(anchor_p, y, k, noise):
    return 1 / (1 + np.exp(-(logit(anchor_p) + k * (2 * y - 1) + noise)))


def task(args):
    model, seed, test_logits, held_logits, y, y_held, fold, fold_held, len_test, len_held, proxies = args
    test_logits, held_logits = test_logits.astype(np.float64), held_logits.astype(np.float64)
    n = len(y)
    quota = budgets(n, RATE)
    rows_i = np.arange(n)
    ce, ce_h = ce_table(test_logits, y), ce_table(held_logits, y_held)
    random_ce = float((ce @ weights(n, quota)).mean())
    oracle_ce = float(ce[rows_i, solve(ce, quota, seed).mask].mean())
    base_t, base_h = own_features(test_logits, len_test), own_features(held_logits, len_held)
    out = []
    for k, (p_test, p_held) in proxies.items():
        wb = solve(expected_table(test_logits, np.column_stack((1 - p_test, p_test))), quota, seed)
        x_t, x_h = np.column_stack((base_t, logit(p_test))), np.column_stack((base_h, logit(p_held)))
        predicted = np.zeros((n, 4))
        for f in np.unique(fold):
            t, h = fold == f, fold_held == f
            predicted[t] = fit_predict(x_h[h], ce_h[h], x_t[t])
        pa = solve(predicted, quota, seed)
        gap = oracle_ce - random_ce
        out.append({"model": model, "seed": seed, "k": k,
                    "wb_share": (float(ce[rows_i, wb.mask].mean()) - random_ce) / gap,
                    "pa_share": (float(ce[rows_i, pa.mask].mean()) - random_ce) / gap,
                    "certified": bool(wb.certified and pa.certified)})
    return out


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
    cat = lambda arrs, key: np.concatenate([a[key] for a in arrs])  # noqa: E731
    y, y_held = cat(tests, "labels").astype(int), cat(helds, "labels").astype(int)
    fold = np.concatenate([np.full(len(t["labels"]), k) for k, t in enumerate(tests)])
    fold_held = np.concatenate([np.full(len(h["labels"]), k) for k, h in enumerate(helds)])
    len_test, len_held = cat(tests, "anchor_steps").astype(float), cat(helds, "anchor_steps").astype(float)
    seeds = manifest["seeds"]

    def anchor(arrs):
        return np.mean([1 / (1 + np.exp(-(cat(arrs, f"text_anchor__{s}")[:, 0, 1] - cat(arrs, f"text_anchor__{s}")[:, 0, 0])))
                        for s in seeds], axis=0)

    a_test, a_held = anchor(tests), anchor(helds)
    rng = np.random.default_rng(2027)
    e_test, e_held = rng.standard_normal(len(y)), rng.standard_normal(len(y_held))
    proxies = {k: (synthetic(a_test, y, k, e_test), synthetic(a_held, y_held, k, e_held)) for k in STRENGTHS}
    info = {k: info_beyond_anchor(a_held, a_test, p[1], p[0], y_held, y, fold, fold_held) for k, p in proxies.items()}
    fusion = [m for m in manifest["models"] if m != "text_anchor"]
    tasks = [(m, s, cat(tests, f"{m}__{s}"), cat(helds, f"{m}__{s}"), y, y_held, fold, fold_held, len_test, len_held,
              proxies) for m in fusion for s in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for chunk in pool.map(task, tasks) for r in chunk]
    result = {"strengths": [], "certified_share": float(np.mean([r["certified"] for r in rows]))}
    for k in STRENGTHS:
        sub = [r for r in rows if r["k"] == k]
        per_model = {m: (np.mean([r["wb_share"] for r in sub if r["model"] == m]),
                         np.mean([r["pa_share"] for r in sub if r["model"] == m])) for m in fusion}
        result["strengths"].append({"k": k, "info_nats": info[k],
                                    "wb_share": float(np.mean([v[0] for v in per_model.values()])),
                                    "pa_share": float(np.mean([v[1] for v in per_model.values()]))})
        print(f"k={k:<5} info {info[k]:.3f}  WB {result['strengths'][-1]['wb_share']:.2f}  "
              f"PA {result['strengths'][-1]['pa_share']:.2f}", flush=True)
    (out / "heldout_sweep.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
