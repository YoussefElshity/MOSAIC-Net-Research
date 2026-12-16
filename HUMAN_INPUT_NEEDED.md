# Remaining human inputs before course submission

The public source repository is available at <https://github.com/YoussefElshity/MOSAIC-Net-Research>. The items below still require an author, team, or instructor decision; do not mark them complete without confirmation.

## Team and course decisions

- **Team size:** the course guide says teams have 3–4 members, while this paper lists six student authors. Obtain the instructor's approval or follow the instructor's direction on authorship.
- **Course template:** the editable `report_template.zip` or its LaTeX source was not present in the workspace. Confirm whether the existing layout is acceptable or obtain and apply the required template.
- **Peer evaluations and sign-off:** complete the required peer evaluations and obtain team/instructor submission sign-off.

## Author confirmation

- **Individual contributions:** each student must confirm their contribution from team records. The initial Git commit imports the package as one bundle and cannot establish individual roles. Dr. Essam Abdellatef is listed as supervisor only.
- **Final manuscript verification:** all six student authors should review the final claims, numbers, citations, and LLM-use statement. The current statement does not claim that this review has happened.

## Reproducibility and sharing

- **Processed-feature license:** confirm the license for the processed MultiBench CMU-MOSI feature derivative before redistributing it or claiming full data clearance. The processed MOSI input and prepared MHEALTH pickle are excluded from the public repository.
- **Tests:** `pytest` was installed in a temporary environment, but test collection failed because the available host Python is 3.9 and the code uses Python 3.10+ union-type syntax. The documented environment pins Python 3.12; run the two test files there and record the result before claiming a pass.
- **Audio-probe runtime:** the saved export has no per-fit timing log. Add a runtime only if an authentic record is available; otherwise retain the limitation.
- **Final Git tag:** after the team approves the exact final submission, tag that commit and record the tag name in the handoff.

## Submission status

The current named manuscript compiled locally with Tectonic to 12 pages and the anonymous manuscript to 11 pages. References are the final section after the appendices; in the named PDF the list continues onto page 12. Overleaf has not yet been updated with this latest bundle; import `paper/MOSAIC-Net-Overleaf.zip` and confirm its own build if Overleaf is the submission route. The self-review is an internal check, not an instructor grade, and it does not establish eligibility for full marks.
