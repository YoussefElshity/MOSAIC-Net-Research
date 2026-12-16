# Self-review: MOSAIC-Net Under Fixed Modality Availability

**Review basis:** `course_material/review_form.pdf` (Final review – Deep Learning Research Paper Project; main-track readiness requires every T and I criterion at level 3 or higher, T1+I1 at least 7/8, and R1/R2 at least 3). The form also requests a summary, strengths, weaknesses, questions, limitations/ethics, criterion scores, readiness, and reviewer confidence.  
**Reviewers:** two independent-style internal reviews, Reviewer A (methods/evidence) and Reviewer B (writing/reproducibility).  
**Date:** 2026-12-16.  
**Author count:** six supplied names; the form's P2 table has four member rows, so P2 is not scored here.

## Summary

The paper tests whether robust training reduces loss under reassignment of fixed audio and video availability quotas. A frozen text reference with optional residual fusion is compared against a matched random-training model using a label-aware, offline worst-loss assignment. Five-seed CMU-MOSI test findings are explicitly exploratory because the test fold was inspected during development; the small conservative worst-case reduction has a two-sided sign-flip p-value of 0.0625, while ordinary utility does not improve. The validation-only audio probe finds no usable gain over text, MHEALTH is inconclusive, and a retrospective audit shows that the validation-selected configuration is not the best saved variant on the examined test fold. The paper does not claim deployment utility or a new general robust-optimization method.

## Strengths

- **T2:** The revised Methodology begins with a plain-language overview, defines the frozen anchor, masks and quotas, separates training and evaluation assignment sets, explains the robust objective and schedule, and gives the procedure in an algorithm.
- **I1:** Tables, Figure 1, result macros, and `number_trace.csv` are generated from saved exports. The README now maps exactly one command to each of Tables 1–8 and Figure 1, documents saved seeds and configs, and provides an environment file.
- **I3:** The main result includes paired uncertainty, the exact sign-flip result, and a clear limitation that seed intervals omit test-set sampling variance. Ordinary utility is explicitly unconfirmed.
- **R2:** The abstract and introduction now connect claims to specific tables/figures; the exploratory test-fold status and variant audit are disclosed without retuning the headline model.
- **P1:** The figure now uses 15 marker/color combinations with a key and no direct labels in the crowded zoom panel. The anonymous switch suppresses identities, student IDs, affiliation, supervisor, contributions, and acknowledgments.
- References are linked, capitalization is protected in BibTeX, and every bibliography key is cited. `reference_check.md` lists the checked source URL and a yes/no verification status for every entry.

## Weaknesses (most serious first)

- **I1, P1:** The local TeX build remains blocked before manuscript parsing because `natbib.sty` is unavailable and the local TeX engine cannot reach its package server. Overleaf successfully compiled both named and anonymous builds at 12 pages; after moving the exploratory variant audit into Results, the main text spans six pages (Introduction through Conclusion), within the eight-page cap. The Overleaf logs showed zero errors and zero warnings, and the PDF accessibility tree exposed clickable citation and cross-reference targets. The anonymous title page and front-matter audit passed. A final page-layout concern remains: references continue onto page 12; page 11 contains the tail of the appendices and the opening references. The 15-row exploratory variant table is now in Results as Table 3, keeping it with its interpretation; the References are still required as the final section.
- **T1, T3, I2:** The central MOSI test fold was previously examined, only five paired seeds support the headline comparison, and saved test variants rank ahead of the validation-selected configuration. The result is exploratory and does not establish generalization. A new untouched evaluation would be needed for confirmatory evidence; test results must not be used to choose a replacement model.
- **I1:** A public repository now exists at `https://github.com/YoussefElshity/MOSAIC-Net-Research`, with one initial bundled-import commit. That commit provides a repository URL but cannot support an author-by-author contribution audit; the final Git tag still depends on team approval.
- **I1, R1:** `report_template.zip` or its LaTeX source is absent. The current source keeps the existing layout and now prominently says the course template was not applied; exact template compliance is unresolved.
- **I1:** `python -m pytest -q tests/test_mosaic_v2.py tests/test_mosaic_audio_probe.py` was attempted and failed immediately because `pytest` is not installed in the active system Python (`No module named pytest`). Install the project dependencies, then rerun the command before claiming a pass.
- **I1, T3:** Processed MultiBench feature licensing and the audio-probe runtime remain unconfirmed or unlogged. The README and manuscript do not claim otherwise.
- **R1, P2:** The supplied course guide says teams have 3–4 members but the author block has six names. Instructor approval is needed. The rubric's P2 form has four member slots and does not fit the supplied author count.

## Questions for the authors

1. Has the instructor approved a six-author team under the course's 3–4-member rule?
2. Can the instructor provide the editable course template, if exact source-template use is required?
3. What final Git tag should be submitted after team approval?
4. What did each student actually contribute, and does each author approve their own draft CRediT line?
5. Is there an authoritative license statement for the processed MultiBench feature file and an authentic audio-probe runtime log?
6. Have all authors reviewed the final manuscript and confirmed the LLM-use statement?

## Limitations and ethics

The stress test uses labels to maximize held-out loss and is not a deployable assignment policy. MOSI test observations were examined during development, so all MOSI test claims and the variant audit are exploratory. The headline comparison has five paired seeds on one primary multimodal dataset; seed intervals omit test sampling uncertainty. The validation set contains few source videos. Ordinary utility is not improved, and no joint benefit is confirmed. The test-fold ranking is retrospective and did not alter model selection. MOSEI was not run because the validation-only advance criterion was not met. MHEALTH has only two held-out participants and is inconclusive. Both tasks use processed features; the processed MultiBench feature license and audio-probe runtime remain unresolved.

## Scores

| Code | Criterion | Weight | Reviewer A level | Reviewer B level | Agreed level | Weighted marks | One-line justification |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R1 | Structure | 1 | 3 | 2 | 2 | 2 | Required sections and anonymity switch exist, but exact course template is unavailable and course-template compliance is unresolved. |
| R2 | Content and writing | 1 | 3 | 3 | 3 | Claims are qualified and findings/limitations are clearly stated; final human approval remains pending. |
| T1 | Novelty and positioning | 1 | 2 | 2 | 2 | The contribution is a narrow empirical framing; examined test data and no locked confirmation prevent a strong novelty claim. |
| T2 | Method design and soundness | 2 | 3 | 3 | 3 | Quota design, matched control, objective, selection, and label-aware evaluator are described; limitations are explicit. |
| T3 | Experimental design | 1 | 2 | 2 | 2 | Five seeds and validation selection help, but the test fold was previously examined and the small validation set limits inference. |
| I1 | Implementation and reproducibility | 1 | 2 | 2 | 2 | Saved results/configs and generator exist; tests, local TeX build, page count, URL, license, runtime, and commit evidence remain unresolved. |
| I2 | Experimental rigor | 2 | 2 | 2 | 2 | The matched pair is paired and selected on validation, but the benchmark is exploratory and variant budgets differ. |
| I3 | Results analysis | 1 | 3 | 3 | 3 | Uncertainty, utility non-improvement, audio/MHEALTH outcomes, and unfavorable test-fold variants are reported candidly. |
| P1 | Presentation (team) | 1 | 2 | 2 | 2 | Both rendered PDFs were inspected; the main-text limit passes, but the last page has avoidable whitespace and six-author course approval is pending. |

**Team subtotal:** 26 / 44 weighted marks. This is a conservative engineering self-review, not an instructor grade. Reviewer A confidence: 3/5 for source/evidence review, 3/5 for compiled presentation. Reviewer B confidence: 3/5 for manuscript content, 3/5 for PDF/rendering status.

**Readiness recommendation:** Not ready for final submission. R1 is below 3; T1, T3, I1, and I2 are below 3; T1+I1 is 4/8, below the required 7/8. The main-track threshold is not met. Finish the listed verification and course sign-offs. This review does not count as the six authors' peer evaluations.

## Fixes completed in this revision

- Renamed Method to Methodology, added an overview and equation lead-ins, and separated rate-pair, availability-mask, and seed notation.
- Expanded the introduction in the requested order and added the exploratory-variant-audit contribution.
- Moved the bibliography to the end, set clickable colored citation/reference links, and prevented checklist items 9–10 from splitting.
- Reworked Figure 1 with distinct marker/color combinations and a shared key, without labels on the right-panel points.
- Explained the difference between the 0.001356 aggregate-mean gap closure and 0.001335 conservative paired reduction.
- Added a factual code-availability note, a named-only explanation that student roles cannot be attributed from the supplied project history, a transparent LLM-use verification statement, honest checklist responses, environment file, README command map, reference checks, and submission flags.

## Remaining verification

- The References still extend to page 12. The exploratory variant table has been moved into Results as Table 3, with the appendix now pointing to it. Page 11 holds the appendix tail and opening references; the remaining references continue on page 12. Compressing them further would make the reference layout cramped.
- Local TeX compilation is still blocked by unavailable `natbib.sty`; the named and anonymous Overleaf builds succeeded at 12 pages, with 12 pages total and six pages from Introduction through Conclusion in the named build; zero errors/warnings, resolved clickable citation/cross-reference targets, and the anonymous identity audit passed in the Overleaf builds.
- Update the manuscript and bundle with the new public repository URL, compile and inspect the revised PDFs, and confirm each student contribution, course template/team-size decision, license, runtime, peer evaluations, Git tag, and human verification.
- Run `python -m pytest -q tests/test_mosaic_v2.py tests/test_mosaic_audio_probe.py` in the documented project environment and report its actual result. The previous attempt failed because `pytest` was unavailable in the active system Python.
