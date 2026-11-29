# F26-13 — Project Division for Phase 6 (Documentation & Final Report)

**Project:** Confidence-Aware Self-Prompting for Robust Polyp Segmentation Under Image and Domain Shifts
**Track:** A (Research & Development)
**Phase 6 in the guidelines (§3.6):** "Prepare a technical report (in LaTeX) covering: methodology and architecture diagrams; challenges faced during implementation (e.g., environment setup, training convergence)." For Track A the final deliverable is "a rigorous technical paper and a codebase for reproducibility" (§2.1).
**TA submission text:** GitHub repository link (code, README with setup and usage instructions, scripts, final report), updated technical report (PDF / LaTeX), updated model files; the report covers abstract and summary, methodology and architecture diagrams, implementation steps and workflow, challenges, key insights, error analysis and evaluation summary, and instructions to run the code and reproduce the results. A video is not required for this phase. Checklist: `docs/requirements/phase6_requirements.md`.
**Decision:** DL-48.

| Member | Name | Phase 6 work |
|---|---|---|
| Member 1 | Kashish Fatima (24L-2605), lead | LaTeX project and CI build, abstract, introduction, related work, experimental setup, conclusion, team contributions, integration, GCR upload |
| Member 2 | Khushbakht Sohail (24L-2604) | Datasets and preprocessing with the data-pipeline diagram, detector characterization and baseline, interactive demo, appendix tables |
| Member 3 | Zahra Saeed (24L-2512) | Architecture diagram and CASP algorithm, methodology, implementation and workflow, main results, ablation and second seed, error analysis and theory, reproducibility instructions, challenges and limitations, README, model release, submission package |

Each member wrote up the parts they built in Phases 2–5.

---

## 1. Scope

1. Writing and packaging only: no new experiments. Every number in the report comes from the committed tables in `docs/tables/phase3/`, `phase4/` and `phase5/`.
2. One paper covering the whole project, built from the Phase 2–5 reports.
3. Architecture and methodology diagrams: system architecture with the CASP decision path and the fallback rule; CASP algorithm; data pipeline.
4. Implementation steps and workflow, with the script or notebook for every step.
5. Challenges faced: environment setup, data access, the published baseline code, training convergence, compute limits, the acceptance rule that never fired.
6. Instructions to run the code and reproduce every table, in the report and in the README.
7. Model files: the two trained detectors as files of the GitHub release `v1.0`; SAM 2 from its official checkpoint.

---

## 2. Report sections and owners

| Section | File | Member |
|---|---|---|
| Abstract | `sections/abstract.tex` | 1 |
| Introduction | `sections/introduction.tex` | 1 |
| Related work | `sections/related_work.tex` | 1 |
| Datasets and preprocessing (Fig. 2 data pipeline) | `sections/data.tex` | 2 |
| Detector characterization and baseline | `sections/bias_analysis.tex` | 2 |
| Methodology (Fig. 3 architecture, Fig. 4 CASP algorithm) | `sections/methodology.tex` | 3 |
| Implementation and workflow | `sections/implementation.tex` | 3 |
| Experimental setup | `sections/experimental_setup.tex` | 1 |
| Main results | `sections/results.tex` | 3 |
| Ablation and second seed | `sections/ablation.tex` | 3 |
| Error analysis and theoretical insights | `sections/error_analysis.tex` | 3 |
| Interactive demo | `sections/demo.tex` | 2 |
| Running the code and reproducing the results | `sections/reproducibility.tex` | 3 |
| Challenges and limitations | `sections/challenges.tex` | 3 |
| Conclusion | `sections/conclusion.tex` | 1 |
| Team contributions | `sections/team_contributions.tex` | 1 |
| Appendix: corruption and subgroup tables, examples | `appendix/tables.tex` | 2 |
| `main.tex`, `references.bib`, CI build | `docs/final_report/`, `.github/workflows/build_final_report.yml` | 1 |

---

## 3. Other files

| Path | What | Member |
|---|---|---|
| `README.md` | setup, model files, running the pipeline, analysis, demo, report build | 3 |
| GitHub release `v1.0` | `yolov8m_kvasir_s42_best.pt`, `yolov8m_kvasir_s43_best.pt` | 3 |
| `docs/submissions/phase6/` | `F26-13.pdf` and the LaTeX source as a zip | 3 |
| `docs/requirements/phase6_requirements.md` | TA text and checklist | 3 |
| `docs/decision_log.md` | DL-48 and change-log rows | 1, 3 |

---

## 4. Method rules

- Every number in the report comes from a committed table; the source table is named in a comment at the top of each section file.
- One set of names everywhere: B, T, C, C-all, C-noiter, O, F (F_T, F_C); Kvasir-SEG, CVC-ClinicDB; YOLOv8-m, SAM 2 Hiera-L.
- Every figure and table is referenced in the text and has a caption that can be read on its own.
- External code, datasets and models are cited.
- No experiment is re-run and no result changes in this phase.

---

## 5. Open items at the end of the project

| # | Item | Outcome |
|---|---|---|
| O5 | Kaggle run | not needed; described in the report's challenges section |
| O7 | Candidate-mask agreement signal | listed as future work in the report's limitations |
| — | More than two detector seeds | listed as a limitation |
