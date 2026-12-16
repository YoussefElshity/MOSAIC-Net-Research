"""Build a standalone Kaggle notebook from the reviewed source tree."""

import hashlib
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "mosaic_v2"


def main():
    files = {
        path.relative_to(ROOT).as_posix(): path.read_bytes().decode("utf-8")
        for pattern in ("*.py", "configs/*.json")
        for path in sorted(PACKAGE.glob(pattern))
    }
    runner = ROOT / "scripts" / "run_mosaic_audio_probe.py"
    files["mosaic_audio_probe_runner.py"] = runner.read_bytes().decode("utf-8")
    cells = []

    def add(kind, source):
        cell = {"cell_type": kind, "id": f"mosaic-v2-{len(cells):02d}", "metadata": {},
                "source": dedent(source).strip().splitlines(keepends=True)}
        if kind == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
    # MOSAIC-Net V2 on Kaggle

    Attach the trusted MultiBench CMU-MOSI **mosi_raw.pkl** as input. A GPU is recommended for the long experiment. Use **Run All** once. The default **pilot** uses every eligible MOSI clip, five development seeds and five evaluation seeds. **research** uses a longer budget and ten evaluation seeds. **diagnostic** reads results on validation only, and **smoke** verifies infrastructure with a small subset.

    The notebook selects components using validation results. Robust training of the selected model is enabled after positive nominal validation gain. Ordinary and worst-case results can therefore reveal a failure even when the run completes. MOSI remains a development benchmark.

    Set MODE to **audio_probe** to compare text alone, matched audio, and shuffled audio on MOSI validation. It fits one three-epoch audio correction per development seed and scores full and half audio availability. The summary reports paired gains and 95% intervals across source videos.

    For independent sentiment confirmation, attach the official MultiBench **mosei_raw.pkl** and the development **selection.json**. Change MODE to **confirmation** and set LOCK_PATH. For the participant-held-out sensor task, use **mhealth** and attach **mhealth_v2.pkl** and the same lock. Both paths refit the preselected architecture. To resume on the same runtime, point RESUME_RUN at a saved run directory containing checkpoints.
    """)
    add("code", """
    from pathlib import Path

    MODE = "pilot"                    # pilot, research, diagnostic, audio_probe, smoke, confirmation, mhealth
    DATA_PATH = None                   # Optional explicit trusted pickle path
    LOCK_PATH = None                   # Required for confirmation
    RESUME_RUN = None                  # Optional previous run folder, including checkpoints
    DEVICE = "auto"                    # auto, cuda, cpu

    KAGGLE_INPUT = Path("/kaggle/input")
    WORK = Path("/kaggle/working")
    if not WORK.is_dir():
        WORK = Path.cwd()
    OUTPUT = WORK / "output" / "mosaic_v2"
    """)
    encoded = json.dumps(files, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(encoded.encode()).hexdigest()[:12]
    add("code", f"""
    # The embedded package snapshot is generated from the modular workspace source.
    import json
    import sys

    modules = json.loads({encoded!r})
    source_root = WORK / "_mosaic_v2_source" / "{sha}"
    for relative, source in modules.items():
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\\n") as handle:
            handle.write(source)
    sys.path.insert(0, str(source_root))
    """)
    add("code", """
    from IPython.display import display
    import pandas as pd

    if MODE not in {"pilot", "research", "diagnostic", "audio_probe", "smoke", "confirmation", "mhealth"}:
        raise ValueError(f"Unknown mode {MODE!r}.")
    if MODE in {"confirmation", "mhealth"} and not LOCK_PATH:
        raise ValueError("Set LOCK_PATH to the saved development selection.json.")
    if MODE == "mhealth":
        print("MHEALTH input roles: chest anchor, left ankle in the audio slot, right lower arm in the video slot.")
    if DATA_PATH is None:
        filename = {"confirmation": "mosei_raw.pkl", "mhealth": "mhealth_v2.pkl"}.get(MODE, "mosi_raw.pkl")
        matches = sorted(KAGGLE_INPUT.rglob(filename))
        local = Path("data") / filename
        if not matches and local.is_file():
            matches = [local]
        if len(matches) != 1:
            raise FileNotFoundError(f"Attach exactly one {filename}, or set DATA_PATH. Found {matches}.")
        DATA_PATH = matches[0]

    if MODE == "audio_probe":
        from mosaic_audio_probe_runner import run as run_audio_probe

        results = run_audio_probe(DATA_PATH, OUTPUT, DEVICE, resume=RESUME_RUN)
        summary = json.loads((results / "audio_probe_summary.json").read_text(encoding="utf-8"))
        print(f"CMU-MOSI validation | {summary['validation_clips']} clips | {summary['validation_source_videos']} source videos")
        display(pd.read_csv(results / "per_seed_results.csv"))
        for label, key in (("100%", "full_availability"), ("50%", "half_availability")):
            for comparison, gain in summary[key]["comparisons"].items():
                low, high = gain["ci95_source_video"]
                print(f"{label} audio | {comparison.replace('_', ' ')} {gain['mean']:+.6f} | 95% CI [{low:+.6f}, {high:+.6f}]")
        print("Decision:", summary["decision"].replace("_", " "))
    else:
        from mosaic_v2.__main__ import run

        config = source_root / "mosaic_v2" / "configs" / f"{MODE}.json"
        results = run(DATA_PATH, config, OUTPUT, DEVICE, resume=RESUME_RUN, lock=LOCK_PATH)
        selection = json.loads((results / "selection.json").read_text(encoding="utf-8"))
        print("Validation selection:", selection["selected_architecture"], selection["selected_controller"])
        if (results / "goal_check.json").exists():
            print(json.dumps(json.loads((results / "goal_check.json").read_text(encoding="utf-8")), indent=2))
            table = pd.read_csv(results / "summary.csv")
            display(table[table["family"].isin(["random_0.5_0.5", "worst_0.5_0.5"])][
                ["model", "family", "cross_entropy_mean", "accuracy_mean", "macro_f1_mean", "fusion_benefit_mean"]
            ])
            from IPython.display import Image
            display(Image(filename=str(results / "fusion_tradeoff.png")))
    print("Saved outputs:", results)
    """)
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    (ROOT / "mosaic_net_v2_kaggle.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
