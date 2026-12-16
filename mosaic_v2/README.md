# MOSAIC-Net V2 experiment

The [Kaggle notebook](../mosaic_net_v2_kaggle.ipynb) embeds the same Python modules as this directory. Attach the trusted MultiBench `mosi_raw.pkl` and run all cells. The default pilot compares models with five evaluation seeds. `research` expands the budget and uses ten evaluation seeds. `diagnostic` stops after validation. `audio_probe` isolates audio on validation. `smoke` exercises the complete workflow on a truncated split.

## Run from the workspace

Install the platform-appropriate PyTorch wheel, followed by the remaining packages in [requirements-mosaic-v2.txt](../requirements-mosaic-v2.txt). The earlier notebook and the reference Kaggle export are retained for V1 reproduction.

```bash
python -m pytest -q tests/test_mosaic_v2.py
python -m mosaic_v2.reproduce_v1 --data data/mosi_raw.pkl --output output/mosaic_v2/v1_reproduction
python -m mosaic_v2 --data data/mosi_raw.pkl --config mosaic_v2/configs/pilot.json
python -m mosaic_v2 --data data/mosi_raw.pkl --config mosaic_v2/configs/research.json
```

`--device cpu` reproduces the reported pilot runtime. `--resume` takes a saved run folder with `checkpoints/`. Checkpoint identities include the data and source digests, runtime, training settings, seed, and parent checkpoint. Save Kaggle’s output before discarding the session.

## Audio benefit probe

Set `MODE = "audio_probe"` in the notebook and use **Run All**, or run the command below from the project directory.

```sh
python -m scripts.run_mosaic_audio_probe --data data/mosi_raw.pkl --device cpu
```

The probe freezes the V2 text anchor and fits a small audio correction for three epochs on the fit split with each of the five pilot development seeds. It checks the same MOSI validation clips under text alone, correctly matched audio, and ten fixed audio permutations across source videos. Each permutation moves the audio features and their time mask together and uses each track once. The secondary comparison uses ten fixed masks with audio available for 100 of the 201 clips per mask. Missing audio returns the text logits exactly.

`per_seed_results.csv` reports cross-entropy and paired gains for both audio availabilities. `audio_probe_summary.json` includes 95% intervals from resampling the nine recipient source videos and the decision based on full availability. Positive gains mean lower cross-entropy with matched audio. Both gains must be positive and both intervals must lie above zero before proceeding to a locked CMU-MOSEI experiment. Positive gains with an interval containing zero are inconclusive. `validation_design.npz` records the donor assignments and availability masks in validation clip order.

`mosi_folds.json` contains the [CMU Multimodal SDK video lists](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/blob/main/mmsdk/mmdatasdk/dataset/standard_datasets/CMU_MOSI/cmu_mosi_std_folds.py). The loader validates video IDs and checks speaker overlap when speaker metadata is supplied. [MultiBench feature release](https://github.com/pliang279/MultiBench#affective-computing)

## Development protocol

1. Reserve source videos inside the official training fold for benefit supervision. Split those videos again for probability calibration. Fit input scaling and the reference anchor on the classifier-fit partition.
2. Compare mean summaries, BiGRU, temporal attention and a lightweight Transformer on validation. Compare the text adapter, interaction choices and separate residual gates one stage at a time. Record unimodal feature probes, oracle headroom, and the effect of permuting optional sequences across validation clips.
3. Compare frozen-candidate benefit estimates with confidence, entropy and margin gates. The supervised target is anchor cross-entropy minus candidate cross-entropy. The fitted candidate and its targets are detached. At inference the head uses observed features and model scores. A monotone probability calibration map uses separate source videos.
4. Proceed to robust fitting after positive nominal validation gain. Compare fixed, linear and validation-adaptive schedules, marginal and joint constraints, and an exploratory wider assignment window. The fixed full benefit-aware architecture and its matched random and removal controls have separate rows.
5. Freeze the selection and refit with fresh seeds. The CMU-MOSI test is a development benchmark because it was examined in earlier iterations.

### Availability and attribution

Mask integers are **0** for text alone, **1** for text plus audio, **2** for text plus video and **3** for all three. Bit 0 is audio and bit 1 is video. The optional budget is floored at each split or batch size. A joint constraint locks counts for all four mask IDs. The optimizer records feasible loss, its upper bound, optimality status and runtime. The 50% evaluation reports both partitioned and split-level assignments.

Structured masks use transcript length or confidence from the shared anchor. Worst-loss masks use labels after prediction and represent offline stress tests. Accuracy, macro-F1 and AUROC in the corresponding rows describe those assignments. The label-aware oracle measures headroom from the already fitted candidates.

### Result files

- `validation_search.csv` contains architecture, controller and robustness comparisons. `selection.json` records the frozen choice.
- `unimodal_signal_probes.csv` and `nominal_signal_diagnostics.csv` measure standalone feature signal, alignment sensitivity, and oracle headroom.
- `mask_results.csv`, `per_seed_results.csv`, `summary.csv`, `paired_differences.csv`, `rate_goal_checks.csv`, and `goal_check.json` capture held-out results.
- `training_runs.csv`, `training_history.csv`, `run_config.json`, `data_audit.json`, and checkpoints track reproducibility. `fusion_tradeoff.png` places nominal benefit and worst loss on one figure.

Nominal confidence intervals cover paired seeds and separately resample source videos. Worst-case intervals resample seeds for split-level differences. The paired sign-flip test assumes symmetric differences under the null. Inference timing is measured after warmup for an all-available forward, with four-mask timing listed separately. `missmodal_binary_adaptation` uses contrastive, distribution and sentiment alignment on the local lightweight encoder.

## Independent confirmation

Attach the [MultiBench CMU-MOSEI release](https://drive.google.com/drive/folders/1A_hTmifi824gypelGobgl2M-5Rw9VWHv) as `mosei_raw.pkl`. The command refits locked settings using MOSEI training data and selects checkpoints on its own validation fold before testing.

```bash
python -m mosaic_v2 --data data/mosei_raw.pkl --config mosaic_v2/configs/confirmation.json --lock PATH_TO_DEVELOPMENT_SELECTION_JSON
```

The lock verifies the development dataset and the code fingerprint. Research confirmation requires positive lower confidence limits at 50%, measurable use of both modalities, and positive directional gains at three interior rates.

### MHEALTH cross-task check

The completed cross-task run uses chest motion as its reference and ankle and lower-arm signals as optional streams. The source is the [UCI MHEALTH archive](https://doi.org/10.24432/C5TW22) under CC BY 4.0. The prepared `data/mhealth_v2.pkl` and its JSON manifest include motions from ten participants and exclude the ECG columns. Participants 9 and 10 are held out.

```bash
python scripts/prepare_mhealth_v2.py mhealth_uci.zip data/mhealth_v2.pkl
python -m mosaic_v2 --data data/mhealth_v2.pkl --config mosaic_v2/configs/mhealth.json --lock output/mosaic_v2/mosi_five_seed_pilot_5fcf494532d0/selection.json
```

To regenerate the report tables after the runs, use `python -m scripts.build_mosaic_v2_results` with the V1, MOSI and MHEALTH run folders listed in the report. Compile `mosaic_v2_report.tex` and `mosaic_v2_literature_review.tex` from the `reports/` directory.

Regenerate the Kaggle notebook with `python scripts/build_mosaic_v2_notebook.py` after changing package code or configuration.
