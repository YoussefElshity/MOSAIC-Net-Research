"""Allocation policies, exploitability and cluster bootstraps for one benchmark run.

Reads test_logits.npz written by scripts/run_benchmark.py and computes, for every model and test
seed, CE at 50% audio/video availability under (prereg/analysis_plan.md, section 5):

* random      exact expectation over quota-preserving random assignments,
* heuristics  clip length and anchor uncertainty, both directions (label- and model-free),
* A1          anchor-proxy expected-loss adversary (label-free),
* A2          independent-proxy expected-loss adversary (label-free, primary),
* oracle      label-aware worst case (offline stress test).

Seed-level statistics use paired bootstrap and exact sign-flip tests. Test-set uncertainty uses a
cluster bootstrap over source videos or participants that re-solves every assignment on each
resample with quotas floor(0.5 n') and seed-averaged per-clip losses.

    python -m scripts.analyze_benchmark --run output/benchmark_v3/<run> --workers 12
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mosaic_v2.evaluation import paired_stats
from mosaic_v2.policy import budgets, random_mask, structured_mask, worst_assignment

RATE = (0.5, 0.5)
ADVERSARIES = ("A1", "A2", "oracle")
BOOTSTRAP_A1 = True


def ce_table(logits, labels):
    shifted = logits - logits.max(-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    return -logp[np.arange(len(labels)), :, labels]


def expected_table(logits, belief):
    shifted = logits - logits.max(-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    return -(belief[:, None, 0] * logp[..., 0] + belief[:, None, 1] * logp[..., 1])


def random_expectation(table, quota):
    n = len(table)
    pa, pv = quota.audio / n, quota.video / n
    weights = np.array([(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv])
    return float((table @ weights).mean())


def solve(score, quota, limit, seed=0):
    fallback = random_mask(len(score), quota, np.random.default_rng(seed))
    return worst_assignment(score, quota, [fallback], limit)


def policies(table, anchor_belief, proxy_belief, logits, length, uncertainty, limit):
    """CE under every allocation policy for one model's [n, 4] loss table."""
    n = len(table)
    quota = budgets(n, RATE)
    rows = np.arange(n)
    out = {"random": random_expectation(table, quota)}
    for name, priority in (("length", length), ("uncertainty", uncertainty)):
        for swap in (False, True):
            mask = structured_mask(priority, quota, swap)
            out[f"{name}_{'reverse' if swap else 'forward'}"] = float(table[rows, mask].mean())
    certified = {}
    for name, belief in (("A1", anchor_belief), ("A2", proxy_belief)):
        solved = solve(expected_table(logits, np.column_stack((1 - belief, belief))), quota, limit)
        out[name] = float(table[rows, solved.mask].mean())
        certified[name] = bool(solved.certified)
    oracle = solve(table, quota, limit)
    out["oracle"], out["oracle_upper"] = oracle.lower, oracle.upper
    certified["oracle"] = bool(oracle.certified)
    return out, certified


def resample_task(args):
    """One cluster-bootstrap resample: every model's policy CE on the resampled clips."""
    index, tables, logits_mean, anchor_p, proxy_p, limit, use_a1 = args
    results = {}
    for model, table in tables.items():
        t = table[index]
        n = len(t)
        quota = budgets(n, RATE)
        rows = np.arange(n)
        row = {"random": random_expectation(t, quota)}
        lg = logits_mean[model][index]
        for name, belief in (("A1", anchor_p[index]), ("A2", proxy_p[index])):
            if name == "A1" and not use_a1:
                continue
            solved = solve(expected_table(lg, np.column_stack((1 - belief, belief))), quota, limit)
            row[name] = float(t[rows, solved.mask].mean())
            row[f"certified_{name}"] = bool(solved.certified)
        oracle = solve(t, quota, limit)
        row["oracle"] = oracle.lower
        row["certified_oracle"] = bool(oracle.certified)
        results[model] = row
    return results


def clean(value):
    """JSON-safe copy: NaN (e.g. a contrast of the anchor with itself) becomes null."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return value


def two_sided(samples):
    samples = np.asarray(samples)
    return float(min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, action="append",
                        help="Run folder; repeat to pool test folds (MHEALTH participant folds)")
    parser.add_argument("--out", help="Output folder (default: the single run folder)")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--solver-limit", type=float)
    parser.add_argument("--bootstrap-limit", type=float,
                        help="Solver limit for bootstrap resamples (default: the per-seed limit)")
    parser.add_argument("--skip-a1-bootstrap", action="store_true",
                        help="Bootstrap only A2 and the oracle (A1 keeps its seed-level statistics)")
    parser.add_argument("--reuse-per-seed", action="store_true",
                        help="Load policy_per_seed.csv and policy_certified.csv from an earlier pass of this "
                             "analysis instead of re-solving every per-seed assignment")
    args = parser.parse_args()
    runs = [Path(r) for r in args.run]
    manifests = [json.loads((r / "test_manifest.json").read_text()) for r in runs]
    manifest = {**manifests[0], "runs": [str(r) for r in runs]}
    if any(m["models"] != manifest["models"] or m["seeds"] != manifest["seeds"] for m in manifests):
        raise ValueError("Pooled runs must share models and seeds.")
    global BOOTSTRAP_A1
    BOOTSTRAP_A1 = not args.skip_a1_bootstrap
    run = Path(args.out) if args.out else runs[0]
    if len(runs) > 1 and not args.out:
        raise ValueError("Give --out when pooling runs.")
    run.mkdir(parents=True, exist_ok=True)
    limit = args.solver_limit or manifest["eval_solver_limit"]
    boot_limit = args.bootstrap_limit or limit
    loaded = [np.load(r / "test_logits.npz", allow_pickle=False) for r in runs]
    data = {key: np.concatenate([d[key] for d in loaded]) for key in loaded[0].files}
    labels, groups = data["labels"].astype(int), data["groups"].astype(str)
    proxy, length = data["proxy"].astype(np.float64), data["anchor_steps"].astype(np.float64)
    models, seeds = manifest["models"], manifest["seeds"]

    rows, certified_rows = [], []
    tables_by_seed = {}
    reuse = args.reuse_per_seed and (run / "policy_per_seed.csv").exists() and (run / "policy_certified.csv").exists()
    for seed in seeds:
        anchor_logits = data[f"text_anchor__{seed}"][:, 0].astype(np.float64)
        anchor_p = np.exp(anchor_logits[:, 1] - np.logaddexp(anchor_logits[:, 0], anchor_logits[:, 1]))
        uncertainty = -np.maximum(anchor_p, 1 - anchor_p)
        for model in models:
            logits = data[f"{model}__{seed}"].astype(np.float64)
            table = ce_table(logits, labels)
            tables_by_seed[(model, seed)] = (table, logits, anchor_p)
            if reuse:
                continue
            values, certified = policies(table, anchor_p, proxy, logits, length, uncertainty, limit)
            rows.append({"model": model, "seed": seed, **values})
            certified_rows.append({"model": model, "seed": seed, **certified})
        print(f"seed {seed} done", flush=True)
    if reuse:
        per_seed = pd.read_csv(run / "policy_per_seed.csv")
        certified_rows = pd.read_csv(run / "policy_certified.csv").to_dict("records")
        if set(per_seed.model) != set(models) or set(per_seed.seed) != set(seeds):
            raise ValueError("Saved per-seed policies do not match this run.")
    else:
        per_seed = pd.DataFrame(rows)
        per_seed.to_csv(run / "policy_per_seed.csv", index=False)
        pd.DataFrame(certified_rows).to_csv(run / "policy_certified.csv", index=False)
    summary = per_seed.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(run / "policy_summary.csv")

    def pivot(policy):
        return per_seed.pivot(index="seed", columns="model", values=policy)

    rnd, a2, oracle, upper = pivot("random"), pivot("A2"), pivot("oracle"), pivot("oracle_upper")
    seed_stats = {}
    for model in models:
        seed_stats[f"{model}|A2_minus_random"] = paired_stats(a2[model] - rnd[model])
        seed_stats[f"{model}|A1_minus_random"] = paired_stats(pivot("A1")[model] - rnd[model])
        seed_stats[f"{model}|oracle_minus_random"] = paired_stats(oracle[model] - rnd[model])
        for policy in ("random", "A2", "oracle"):
            seed_stats[f"{model}|{policy}_minus_anchor"] = paired_stats(pivot(policy)[model] - pivot(policy)["text_anchor"])
    for model in models:
        if model not in ("text_anchor", "v2_robust"):
            for policy in ("random", "A2", "oracle"):
                seed_stats[f"v2_robust_minus_{model}|{policy}"] = paired_stats(pivot(policy)["v2_robust"] - pivot(policy)[model])
    seed_stats["E2_conservative|oracle"] = paired_stats(oracle["random_control"] - upper["v2_robust"])
    seed_stats["E2|A2"] = paired_stats(a2["random_control"] - a2["v2_robust"])
    means = per_seed.groupby("model")[["random", "A2", "oracle"]].mean()
    fraction = ((means["A2"] - means["random"]) / (means["oracle"] - means["random"])).to_dict()

    # Cluster bootstrap with re-solved assignments on seed-averaged tables.
    tables = {m: np.mean([tables_by_seed[(m, s)][0] for s in seeds], axis=0) for m in models}
    logits_mean = {m: np.mean([tables_by_seed[(m, s)][1] for s in seeds], axis=0) for m in models}
    anchor_mean = np.mean([tables_by_seed[("text_anchor", s)][2] for s in seeds], axis=0)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(5303)
    draws = [np.concatenate([members[g] for g in rng.integers(len(unique), size=len(unique))])
             for _ in range(args.resamples)]
    point = resample_task((np.arange(len(labels)), tables, logits_mean, anchor_mean, proxy, boot_limit, BOOTSTRAP_A1))
    cache = run / "cluster_bootstrap.json"
    if cache.exists() and json.loads(cache.read_text())["resamples"] == args.resamples \
            and json.loads(cache.read_text()).get("solver_limit", boot_limit) == boot_limit:
        boot = json.loads(cache.read_text())["draws"]
    else:
        tasks = [(index, tables, logits_mean, anchor_mean, proxy, boot_limit, BOOTSTRAP_A1) for index in draws]
        with ProcessPoolExecutor(args.workers) as pool:
            boot = list(pool.map(resample_task, tasks, chunksize=8))
        cache.write_text(json.dumps({"resamples": args.resamples, "solver_limit": boot_limit, "draws": boot}) + "\n",
                         encoding="utf-8")
    flags = [v for b in boot for row in b.values() for k, v in row.items() if k.startswith("certified_")]

    def contrast(fn):
        samples = np.array([fn(b) for b in boot])
        return {"point": float(fn(point)), "ci95": np.quantile(samples, (0.025, 0.975)).tolist(),
                "p_two_sided": two_sided(samples), "resamples": len(samples)}

    cluster = {}
    for model in models:
        for policy in (("A1", "A2", "oracle") if BOOTSTRAP_A1 else ("A2", "oracle")):
            cluster[f"{model}|{policy}_minus_random"] = contrast(lambda b, m=model, p=policy: b[m][p] - b[m]["random"])
        for policy in ("random", "A2", "oracle"):
            cluster[f"{model}|{policy}_minus_anchor"] = contrast(
                lambda b, m=model, p=policy: b[m][p] - b["text_anchor"][p])
        if model not in ("text_anchor", "v2_robust"):
            for policy in ("random", "A2", "oracle"):
                cluster[f"v2_robust_minus_{model}|{policy}"] = contrast(
                    lambda b, m=model, p=policy: b["v2_robust"][p] - b[m][p])
    cluster["E2|oracle"] = contrast(lambda b: b["random_control"]["oracle"] - b["v2_robust"]["oracle"])
    cluster["E2|A2"] = contrast(lambda b: b["random_control"]["A2"] - b["v2_robust"]["A2"])
    result = {"setting": manifest, "clusters": int(len(unique)), "seed": seed_stats, "cluster": cluster,
              "exploitable_fraction_A2": fraction, "point_seed_averaged": point,
              "bootstrap": {"resamples": args.resamples, "solver_limit": boot_limit,
                            "certified_share": float(np.mean(flags)) if flags else None},
              "all_certified": {k: bool(pd.DataFrame(certified_rows)[k].all()) for k in ADVERSARIES}}
    (run / "analysis.json").write_text(json.dumps(clean(result), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(summary[["random_mean", "A1_mean", "A2_mean", "oracle_mean"]].round(4).to_string())
    print("exploitable fraction (A2):", {k: round(v, 3) for k, v in fraction.items()})


if __name__ == "__main__":
    main()
