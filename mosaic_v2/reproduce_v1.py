"""Replay the preserved V1 study with explicit data and output paths."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import ModuleType


def replay(notebook, data, output, gpu=True, smoke=False):
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    module = ModuleType("_mosaic_v1_replay")
    sys.modules[module.__name__] = module
    spec = json.loads(Path(notebook).read_text(encoding="utf-8-sig"))
    for cell in spec["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if cell["id"] == "mosaic-search-01":
            if smoke:
                source = source.replace('RUN_MODE = "study"', 'RUN_MODE = "smoke"', 1)
            source = source.replace(
                "USE_GPU = True", f"USE_GPU = {gpu!r}", 1,
            )
            source += f"\nDATA_PATH = {str(Path(data).resolve())!r}\nOUTPUT_ROOT = Path({str(Path(output).resolve())!r})"
        exec(compile(source, cell["id"], "exec"), module.__dict__)
    return module.RUN_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", default="mosaic_net_mosi_search.ipynb")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    replay(args.notebook, args.data, args.output, not args.cpu, args.smoke)


if __name__ == "__main__":
    main()
