"""Run a single-GPU MOSI development study or a frozen MOSEI confirmation."""

import argparse
import json
from pathlib import Path

from .data import digest
from .study import Study, source_identity


def run(data, config, output, device="auto", folds=None, resume=None, lock=None):
    settings = json.loads(Path(config).read_text(encoding="utf-8"))
    selection = json.loads(Path(lock).read_text(encoding="utf-8")) if lock else None
    if selection is not None:
        if selection["smoke"] or not selection["passed_nominal_screen"] or not selection["selected_robust"]:
            raise ValueError("The lock must come from a development study that passed nominal screening.")
        if selection["source_dataset_sha256"] == digest(data):
            raise ValueError("Confirmation requires an independent feature file.")
        if selection["source_identity"] != source_identity():
            raise ValueError("The code changed after selection. Freeze the same revision for confirmation.")
        if settings.get("limit") or len(set(settings["final_seeds"])) < 5:
            raise ValueError("Confirmation requires the full benchmark and at least five distinct seeds.")
        protocol = selection["train_protocol"]
        settings.update({k: v for k, v in protocol.items() if k != "settings"})
        settings["train"] = protocol["settings"]
    elif folds is None:
        folds = Path(__file__).with_name("configs") / "mosi_folds.json"
    return Study(settings, data, output, folds, resume, device).start(selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Trusted MultiBench mosi_raw.pkl or independent MOSEI file.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("configs") / "research.json"))
    parser.add_argument("--output", default="output/mosaic_v2")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--folds", help="Optional official video ID lists as JSON.")
    parser.add_argument("--resume", help="A previous output run directory with checkpoints.")
    parser.add_argument("--lock", help="Development selection.json to freeze independent benchmark settings.")
    args = parser.parse_args()
    run(args.data, args.config, args.output, args.device, args.folds, args.resume, args.lock)


if __name__ == "__main__":
    main()
