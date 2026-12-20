# MOSAIC-Net paper package

Public GitHub repository: <https://github.com/YoussefElshity/MOSAIC-Net-Research>.

## Allocation stress-test benchmark (paper v3)

The current paper (`paper/main.tex`) is an evaluation study: at fixed audio/video quotas it compares
random allocation, model-free heuristics, label-free adversaries and a label-aware oracle across
seven training methods in five settings (MOSI–GloVe, MOSI–RoBERTa, MOSEI–BERT, MOSEI–RoBERTa, MHEALTH). Exploratory analyses add a pre-allocation adversary (PA) learned from held-out logs, error-maximising adversaries, a family of real proxies, a synthetic proxy-strength sweep, and accuracy / macro-F1 under each allocation. Everything below writes to `output/benchmark_v3/`.

**Analysis plan.** `prereg/analysis_plan.md` fixed settings, seeds, methods, grids, adversaries,
endpoints and tests before the MOSEI and new MHEALTH runs; `prereg/analysis_plan.sha256` logs its
hash at locking and after each dated deviation, and every run folder stores the hash in
`prereg.json`.

**Extra inputs (not redistributed).**

| File | Source | Used for |
| --- | --- | --- |
| `data/mosi_raw.pkl` | MultiBench CMU-MOSI (see `START_HERE.txt`) | MOSI settings |
| `data/external/transcripts/mosi_label.csv` | Hugging Face `tamb2203579/CMU-MOSI` | MOSI transcripts |
| `data/external/mosei_hf/aligned_50.pkl` | Hugging Face `tamb2203579/CMU-MOSEI` (M-SENA release, Apache-2.0) | MOSEI settings |
| `data/external/roberta_sentiment/` | `cardiffnlp/twitter-roberta-base-sentiment-latest` (CC BY 4.0) | RoBERTa anchor and A2 proxy |

**Commands** (from the repository root, Python 3.12, `pip install -r requirements-mosaic-v2.txt transformers`):

```sh
# Derived inputs
python -m scripts.embed_text --features data/mosi_raw.pkl --transcripts data/external/transcripts/mosi_label.csv --out data/derived/mosi_roberta.npz
python -m scripts.prepare_mosei --source data/external/mosei_hf/aligned_50.pkl --out data/derived
python -m scripts.embed_text --features data/derived/mosei_aligned.pkl --transcripts data/derived/mosei_transcripts.csv --out data/derived/mosei_roberta.npz
python -m scripts.prepare_mhealth_folds --data data/mhealth_v2.pkl --out data/derived

# One run per setting (selection, 27-configuration tuning of three baselines, test logits)
python -m scripts.run_benchmark --config mosaic_v2/configs/bench_mosi_glove.json --data data/mosi_raw.pkl --folds mosaic_v2/configs/mosi_folds.json --proxy data/derived/mosi_roberta.npz --lock output/mosaic_v2/mosi_ten_seed_pilot_de71c22dee64/selection.json
python -m scripts.run_benchmark --config mosaic_v2/configs/bench_mosi_roberta.json --data data/mosi_raw.pkl --folds mosaic_v2/configs/mosi_folds.json --reference data/derived/mosi_roberta.npz --proxy data/derived/mosi_roberta.npz
python -m scripts.run_benchmark --config mosaic_v2/configs/bench_mosei_bert.json --data data/derived/mosei_aligned.pkl --reference data/derived/mosei_bert.npz --proxy data/derived/mosei_roberta.npz
python -m scripts.run_benchmark --config mosaic_v2/configs/bench_mosei_roberta.json --data data/derived/mosei_aligned.pkl --reference data/derived/mosei_roberta.npz --proxy data/derived/mosei_roberta.npz
python -m scripts.run_benchmark --config mosaic_v2/configs/bench_mhealth_foldK.json --data data/derived/mhealth_foldK.pkl --proxy logistic --lock output/mosaic_v2/mosi_ten_seed_pilot_de71c22dee64/selection.json   # K = 1..5

# Optional speed-up: pre-fit slices of a setting's tuning grid in parallel (identical results)
python -m scripts.prefit_benchmark --config <config> --data <data> [--reference <npz>] --part k --parts N

# Adversaries, exploitability and cluster bootstraps; then the paper tables
python -m scripts.analyze_benchmark --run output/benchmark_v3/<run>
python -m scripts.analyze_benchmark --run output/benchmark_v3/<mosei run> --bootstrap-limit 10 --skip-a1-bootstrap   # MOSEI

python -m scripts.analyze_benchmark --run <fold1> ... --run <fold5> --out output/benchmark_v3/mhealth_pooled
python -m scripts.build_benchmark_tex --setting MosiG=<run> --setting MosiR=<run> --setting MoseiB=<run> --setting MoseiR=<run> --setting Mhealth=output/benchmark_v3/mhealth_pooled --overleaf paper

# Exploratory analyses (held-out logs, PA, real proxies, sweep, accuracy) and their paper assets
python -m scripts.export_heldout --config <same arguments as run_benchmark> [--roberta data/derived/<x>_roberta.npz] [--bert data/derived/mosei_bert.npz]
python -m scripts.heldout_adversaries --run output/benchmark_v3/<run>      # MHEALTH: --run <fold1> ... --run <fold5> --out output/benchmark_v3/mhealth_pooled
python -m scripts.heldout_sweep --run output/benchmark_v3/<run>            # same --run/--out pattern for MHEALTH
python -m scripts.build_extensions_tex --setting MosiG=<run> --setting MosiR=<run> --setting MoseiB=<run> --setting MoseiR=<run> --setting Mhealth=output/benchmark_v3/mhealth_pooled --overleaf paper
```

`python -m pytest -q tests` runs the original tests and `tests/test_benchmark.py`.

## Paper source and builds

The editable LaTeX manuscript is [paper/main.tex](paper/main.tex). It has a named build and an anonymous build controlled by `\\ifanonymous`; `paper/anonymous.tex` enables the anonymous mode. The package uses the supplied course layout reconstruction because no editable `report_template.zip` is present. See [HUMAN_INPUT_NEEDED.md](HUMAN_INPUT_NEEDED.md) before submission.

Build commands (requires Tectonic):

```sh
sh paper/build_paper.sh
```

The table below lists the generators for the earlier MOSI development study, whose tables now sit in the appendix; the benchmark tables (`generated_benchmark_*.tex`, `generated_exploit_table.tex`, `generated_confirm_table.tex`) come from `scripts.build_benchmark_tex` above. `number_trace.csv` maps generated numerical claims to the saved source files and columns. To regenerate one paper asset, use exactly the corresponding command:

| Paper item | Generator command |
| --- | --- |
| Table 1, main CMU-MOSI comparison | `python3 -B -m scripts.build_paper_evidence --only table1` |
| Table 2, audio probe | `python3 -B -m scripts.build_paper_evidence --only audio` |
| Table 3, exploratory variant audit | `python3 -B -m scripts.build_paper_evidence --only variants` |
| Table 4, MHEALTH check | `python3 -B -m scripts.build_paper_evidence --only mhealth` |
| Table 5, hyperparameters | `python3 -B -m scripts.build_paper_evidence --only hyperparameters` |
| Table 6, availability sweep | `python3 -B -m scripts.build_paper_evidence --only rates` |
| Table 7, benefit-aware ablation | `python3 -B -m scripts.build_paper_evidence --only benefitaware` |
| Input-hash asset (repository trace; not printed in manuscript) | `python3 -B -m scripts.build_paper_evidence --only hashes` |
| Figure 1, trade-off plot | `python3 -B -m scripts.build_paper_evidence --only figure1` |

The full evidence rebuild is `python3 -B -m scripts.build_paper_evidence --only all`. Generated assets should not be edited by hand; edit the manuscript or generator, then rebuild. Input SHA-256 digests are recorded in `START_HERE.txt`; the duplicate table is omitted from the manuscript to keep the appendix compact.

## Environment and saved seeds

Create the base environment from [environment-mosaic-v2.yml](environment-mosaic-v2.yml):

```sh
conda env create -f environment-mosaic-v2.yml
conda activate mosaic-net-v2
```

Install the PyTorch wheel suitable for the machine's CPU/GPU using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the pinned project requirements:

```sh
python -m pip install -r requirements-mosaic-v2.txt
```

The saved MOSI configuration is `mosaic_v2/configs/pilot.json`; its final paired seeds are 101, 202, 303, 404, and 505, and its development seeds are 11, 22, 33, 44, and 55. The selection and execution context are preserved in `output/mosaic_v2/mosi_five_seed_pilot_5fcf494532d0/selection.json` and `run_config.json`. MHEALTH settings are in `mosaic_v2/configs/mhealth.json`; audio-probe settings and fixed permutations are in `output/mosaic_v2/audio_probe/`.

## Saved experiments and data

This package reports the existing saved runs and does not require rerunning them. The processed MOSI input `data/mosi_raw.pkl` is a separate 357 MB download needed only to rerun MOSI experiments; its checksum is in `START_HERE.txt`. The processed MOSI input and prepared MHEALTH pickle are excluded from the public repository; source code, configuration, saved aggregate results, and notebooks are included. Confirm dataset and derived-feature redistribution terms before adding data files. Reruns should write under `reruns/` and must not overwrite `output/`.

Example full reruns are documented in [mosaic_v2/README.md](mosaic_v2/README.md). The requested test command is:

```sh
python -m pytest -q tests/test_mosaic_v2.py tests/test_mosaic_audio_probe.py
```

## Submission handoff

See [HUMAN_INPUT_NEEDED.md](HUMAN_INPUT_NEEDED.md) for the remaining template, author contribution, license, runtime, human verification, Git tag, peer evaluation, and instructor sign-off items. The named title page contains the six supplied student names and IDs, AIE, Alamein International University (AIU), and Dr. Essam Abdellatef as supervisor only. The named-only contribution section is explicitly a draft. The anonymous build suppresses identities, contributions, and acknowledgments. Fresh local named and anonymous PDFs are available at `paper/MOSAIC-Net_paper_named.pdf` and `paper/MOSAIC-Net_paper_anonymous.pdf`; the named version is 12 pages and the anonymous version is 11, with references at the end after the appendices.

The Overleaf bundle is [paper/MOSAIC-Net-Overleaf.zip](paper/MOSAIC-Net-Overleaf.zip). Reference metadata checks are recorded in [reference_check.md](reference_check.md); the rubric self-review is in [self_review.md](self_review.md).
