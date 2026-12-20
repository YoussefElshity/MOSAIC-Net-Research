"""Pre-fit a slice of a setting's baseline tuning grid in a separate process (speed only).

Checkpoint identities are deterministic, so run_benchmark.py later loads these fits instead of
refitting them; results are identical to a sequential run. The helper waits until the main run
has written selection.json, because the anchored backbone depends on it.

    python -m scripts.prefit_benchmark --config ... --data ... [--reference ...] --part 1 --parts 6
"""

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import torch

from mosaic_v2.models import Architecture
from scripts import benchlib as B
from scripts.run_benchmark import BenchStudy
from scripts.run_tuned_missmodal import backbones


class Helper(BenchStudy):
    """Writes through a process-unique temporary file so it never clashes with the main run."""

    def load_or_fit(self, key, factory):
        fn = self.checkpoints / f"{key}.pt"
        if fn.exists():
            payload = torch.load(fn, map_location="cpu", weights_only=True)
            if payload["key"] != key:
                raise ValueError(f"Checkpoint identity mismatch in {fn}.")
            return payload
        payload = {**factory(), "key": key}
        temp = fn.with_suffix(f".{os.getpid()}.tmp")
        torch.save(payload, temp)
        try:
            if not fn.exists():
                os.replace(temp, fn)
        except OSError:
            pass
        finally:
            temp.unlink(missing_ok=True)
        return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--folds")
    parser.add_argument("--reference")
    parser.add_argument("--output", default="output/benchmark_v3")
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--parts", type=int, required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    reference = B.load_reference(args.reference) if args.reference else None
    study = Helper(config, args.data, args.output, args.folds, [], "cpu", reference)
    selection_file = study.run / "selection.json"
    while not selection_file.exists():
        time.sleep(30)
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    arch = Architecture(**selection["selected_architecture"])
    jobs = [(method, spec, lr, weight)
            for method, weights in B.METHOD_WEIGHTS.items()
            for (_, spec), lr, weight in itertools.product(backbones(arch, config["width"]).items(),
                                                           B.LEARNING_RATES, weights)]
    # Work from the end of the grid so the main run (which goes forward) rarely meets a helper.
    mine = jobs[args.part - 1::args.parts][::-1]
    anchors = {seed: study.anchor(seed) for seed in config["development_seeds"]}
    for i, (method, spec, lr, weight) in enumerate(mine, 1):
        for seed, anchor in anchors.items():
            study.extra(method, spec, seed, anchor, lr, weight)
        print(f"part {args.part}: {i}/{len(mine)} {method} {spec.fusion} w{spec.width} lr{lr:g} {weight:g}", flush=True)


if __name__ == "__main__":
    main()
