# Locked analysis plan for the allocation-robustness benchmark (v3)

Written 2026-12-19, before any of the experiments below were run and before any test-fold
result for CMU-MOSEI, the RoBERTa text anchor, the new baselines, the label-free adversaries or
MHEALTH participants 1-8 existed. Every run script records the SHA-256 of this file in its
output. Changes after that point are listed in a dated "Deviations" section at the end; nothing
above it is edited.

## 1. Question

When the number of examples that receive each optional modality is fixed, how much can an
assignment of those modalities raise a model's loss, how much of that rise can an adversary
realise *without labels*, and which training methods reduce it?

## 2. Settings

| ID | Data | Text/anchor input | Status of the test fold |
|----|------|-------------------|-------------------------|
| S1 | CMU-MOSI, MultiBench aligned features | mean-pooled GloVe (existing) | examined during development: exploratory |
| S2 | CMU-MOSI | frozen RoBERTa sentiment encoder | examined during development: exploratory |
| S3 | CMU-MOSEI, MultiBench aligned features (`mosei_senti_data.pkl`) | mean-pooled GloVe | never examined: confirmatory |
| S4 | CMU-MOSEI | frozen RoBERTa sentiment encoder | never examined: confirmatory |
| S5 | MHEALTH, five participant folds | chest accelerometer | folds testing participants 1-8 confirmatory; fold testing 9-10 exploratory |

- Binary sentiment: positive versus negative, neutral (label 0) removed, as in S1.
- RoBERTa encoder: `cardiffnlp/twitter-roberta-base-sentiment-latest`, frozen. The anchor input
  is the mean of the last hidden layer over non-padding tokens (768 dimensions), normalised with
  fit-split statistics. Transcripts come from the CMU-MOSI/MOSEI `label.csv` files; a clip is
  matched by (video id, segment index) and its label must agree with the feature file to 1e-3.
  If fewer than 99% of clips match, the setting is abandoned and reported as such.
- MOSEI uses the official train/valid/test folds in the feature file; fit/calibration are a
  source-video-disjoint 80/20 split of train, as in S1.
- MHEALTH folds: test pairs (1,2), (3,4), (5,6), (7,8), (9,10); validation is the next pair
  cyclically ((3,4) for test (1,2), ..., (1,2) for test (9,10)); the other six participants train.

## 3. Protocol shared by all settings

- Development seeds 11, 22, 33, 44, 55 for every validation choice; test seeds 101, 202, ..., 1010.
- Availability 50% audio and 50% video (quotas floor(0.5 n)); the availability sweep of S1 is
  repeated for every setting as a secondary result.
- The MOSAIC-Net architecture, controller and robust objective are selected on validation by the
  existing screen (`Study.architectural_screen`, `controller_screen`, `robust_screen`), run in
  full for each setting. Unlike S1, the robust stage is always run, whatever the nominal screen
  says, so every setting reports the same methods. MHEALTH reuses the S1 selection (as before).
- Test folds are evaluated only after every selection file for that setting has been written.

## 4. Methods

1. Text anchor (frozen; invariant to allocation).
2. Modality dropout (early fusion, per-modality dropout 0.5).
3. Matched random training (control).
4. Robust training (minibatch-exact worst case), validation-selected.
5. MissModal-style alignment, tuned.
6. Group DRO over the 8 groups (availability code x class): per minibatch, group losses use all
   four codes of every clip; exponentiated-gradient group weights with step size eta. Tuned.
7. MMIN-style imputation: missing audio/video summaries are predicted from text and the other
   modality by small networks trained with an MSE term (weight lambda, targets detached) plus CE
   on random masks and on complete inputs. Tuned.

Methods 5-7 each get the same validation budget as the selected model: a 3 x 3 x 3 grid over
backbone (early fusion width 32, early fusion width 64, the selected text-anchored backbone),
learning rate (2.5e-4, 5e-4, 1e-3) and the method weight (MissModal beta 0.03/0.1/0.3; Group DRO
eta 0.01/0.1/1.0; imputation lambda 0.1/0.3/1.0), each fitted with the five development seeds and
scored by 0.75 x ordinary CE + 0.25 x worst-case CE upper bound on validation, which also picks
checkpoint epochs. MissModal in S1 reuses the existing tuned run.

## 5. Allocation policies (all at 50/50 availability)

- Random: quota-preserving random assignment (ordinary CE; mean of 5 draws).
- Heuristics (label-free, model-free): clip length and anchor uncertainty, each in both
  directions (already in the S1 suite).
- A1 anchor-proxy adversary (label-free): for each clip and code s, expected loss
  sum_y p_anchor(y|x) * CE(model_s(x), y); the assignment maximising the total expected loss under
  the quotas is solved exactly, then scored with true labels.
- A2 independent-proxy adversary (label-free, **primary**): as A1 with an independent predictor:
  the zero-shot RoBERTa sentiment model, P(pos) / (P(pos) + P(neg)), for S1-S4; for S5 a logistic
  regression on pooled statistics of all three sensors fitted on the fit split.
- Oracle: the existing label-aware worst case (offline stress test).

Exploitable fraction = (CE_A2 - CE_random) / (CE_oracle - CE_random), from seed means.

## 6. Endpoints and tests

Primary (confirmatory settings S3, S4):
- E1: CE_A2 - CE_random > 0 for the matched control and for the robust model (4 tests).
- E2: robust minus matched control under the oracle (conservative bound difference) (2 tests).
Holm correction over these 6 tests at alpha = 0.05, using the video-cluster bootstrap p-value.

Secondary (all settings): E1/E2 for every method; exploitable fraction; each method versus the
text anchor under random, A2 and oracle allocation; methods 5-7 versus robust training; the
availability sweep; per-clip harm rates.

Statistics:
- Seed level: paired percentile bootstrap (5000) and exact two-sided sign-flip over 10 seeds.
- Test-set level: cluster bootstrap over source videos (MOSI/MOSEI) or participants (MHEALTH),
  1000 resamples. For contrasts involving a worst case or an adversary, the assignment is
  re-solved on every resample with quotas floor(0.5 n') and per-clip losses averaged over seeds
  first. Two-sided bootstrap p = 2 x min(share <= 0, share >= 0).
- MILP time limits: 12 s per test split for MOSI and MHEALTH, 60 s for MOSEI; any uncertified
  solve is reported with its bounds and the conservative bound is used in contrasts.

## 7. What will not change after test results are seen

Settings, seeds, methods, grids, selection score, adversary definitions, the primary adversary,
endpoints and the correction family above.

## Deviations

- 2026-12-19, before any MOSEI file was opened and before any new run: the MultiBench Google Drive
  download was throttled to tens of kB/s, so S3/S4 use the MMSA release of the same aligned
  CMU-MOSEI features (`Processed/aligned_50.pkl` from the Hugging Face dataset
  `tamb2203579/CMU-MOSEI`: GloVe 300-d text, COVAREP 74-d audio, Facet 35-d video, official folds,
  transcripts included). Its transcripts replace `label.csv` for MOSEI.
- 2026-12-19, after opening the MMSA file and before any MOSEI model was fitted: its text sequence
  is 768-d frozen BERT-base features, not GloVe, so S3 becomes "CMU-MOSEI, frozen BERT". Its anchor
  input is the mean of those features over the BERT attention mask, supplied through the same
  reference swap as RoBERTa. The text sequence passed to the loader is a one-dimensional indicator
  of word-aligned steps (steps where audio or video features are non-zero), so audio/video step
  validity and clip length are unchanged. S4 is unchanged.
- 2026-12-19, before any embedding was computed: transcripts are lowercased before RoBERTa encoding
  (CMU-MOSI transcripts are entirely upper case), with at most 128 tokens per clip.
- 2026-12-20, after the S3 test logits and seed-level policies had been computed, but before its
  cluster bootstrap finished; made to fit the remaining time, not in response to any result:
  (a) the S4 (MOSEI, RoBERTa) run was stopped after six of its ten test seeds and is not analysed.
  Its three primary tests still count in the Holm family of six (conservative).
  (b) The S3 cluster bootstrap uses 300 resamples and a 10 s solver limit per assignment, instead of
  1000 resamples and 60 s, and does not bootstrap A1. Bootstrap p-values are floored at 2/300, and
  the share of certified bootstrap solves is reported.
- 2026-12-20, later the same day: deviation (a) is withdrawn. The S4 run was resumed from its
  deterministic checkpoints and all ten test seeds completed, so S4 is analysed as planned.
  Deviation (b) is narrowed: both MOSEI bootstraps use the planned 1000 resamples; only the
  per-resample solver limit (10 s) and the omission of A1 from the bootstrap remain.
- 2026-12-20, exploratory additions (not confirmatory, run after all preregistered analyses):
  a pre-allocation adversary A3 that never sees optional inputs (scripts/allocation_extensions.py),
  a synthetic proxy-strength sweep, and accuracy / macro-F1 under each allocation.
- 2026-12-20, exploratory revision (not confirmatory, after all preregistered analyses): the
  pre-allocation adversary (renamed PA) now learns from held-out logs, the model's outputs on the
  calibration and validation splits (scripts/export_heldout.py, scripts/heldout_adversaries.py),
  instead of cross-fitting within the test split. The export reloads the saved models without
  refitting, and checks that they reproduce the saved test logits. Added: a family of real proxies
  (logistic regressions on each text representation or sensor subset, fitted on the fit split, and
  the zero-shot classifier), error-maximising adversaries, and a synthetic sweep with per-clip
  Gaussian noise (scripts/heldout_sweep.py). Information beyond the anchor is now measured on the
  test labels with logistic regressions fitted on the held-out logs. A2 is called WB in the paper.
