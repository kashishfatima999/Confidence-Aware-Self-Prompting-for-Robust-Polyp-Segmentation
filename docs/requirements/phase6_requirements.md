# Phase 6 requirements and compliance checklist

Group **F26-13** · AI2002 Artificial Intelligence (BDS-5A), FAST-NUCES Lahore · Track A

## 1. Requirement text

### As received from the TA

> This phase focuses on preparing the final, complete submission of your AI project, including documentation, code, and demonstration of your working model.
>
> **Submission Files (on GCR)**
> - GitHub repository link (compulsory) containing all updated code files (.ipynb / .py), README with setup and usage instructions, any required scripts or supporting files, and the final report
> - Updated technical report (PDF / LaTeX) covering the full project
> - Video link demonstrating your project in action
> - Updated model files (e.g., .pkl / .pt / .h5 as applicable)
>
> **Final report should include:**
> - Abstract and summary of your project
> - Complete methodology and architecture diagrams
> - Detailed implementation steps and workflow
> - Challenges faced during implementation (e.g., environment setup, training convergence)
> - For Track C: Section on "Replication Results" vs. "Reported Paper Results"
> - Key insights, error analysis, and evaluation summary
> - Instructions to run your code and reproduce results

The TA later confirmed: "Video Submission is not necessary for the last phase."

### Project guidelines

> **3.6 Phase 6: Documentation & Final Report** — Prepare a technical report (in LaTeX) covering: methodology and architecture diagrams; challenges faced during implementation (e.g., environment setup, training convergence).

## 2. Compliance checklist

| # | Requirement | Where it is met | Status |
|---|---|---|---|
| R1 | GitHub repository link | https://github.com/kashishfatima999/Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation | done |
| R2 | All code files (.py / .ipynb) and scripts | `src/`, `notebooks/` (02–08), `app/`, `configs/`, `tests/` (100 tests, CI) | done |
| R3 | README with setup and usage instructions | `README.md` §3 (setup, model files), §4 (data, training, runs, analysis, demo, report build) | done |
| R4 | Final report in the repository | `docs/submissions/phase6/F26-13.pdf`; source `docs/final_report/` | done |
| R5 | Updated technical report (PDF / LaTeX) | `F26-13.pdf` (IEEE two-column, LaTeX) and `F26-13_latex_source.zip` | done |
| R6 | Video link | not required for this phase (TA) | — |
| R7 | Updated model files | GitHub release `v1.0`: `yolov8m_kvasir_s42_best.pt`, `yolov8m_kvasir_s43_best.pt`; SAM 2 from its official checkpoint (link in README §3) | done |
| R8 | Abstract and summary | report: Abstract; Introduction (contributions); Conclusion | done |
| R9 | Methodology and architecture diagrams | report: Methodology; Fig. 3 system architecture, Fig. 4 CASP algorithm; Fig. 2 data pipeline | done |
| R10 | Implementation steps and workflow | report: Implementation and Workflow, Table (workflow) | done |
| R11 | Challenges faced | report: Challenges and Limitations (environment, data access, baseline code, training convergence, compute, method) | done |
| R12 | Replication vs reported results | Track C only; this project is Track A | — |
| R13 | Key insights, error analysis, evaluation summary | report: Main Results, Ablation and Replication, Error Analysis and Theoretical Insights, Conclusion; appendix tables | done |
| R14 | Instructions to run the code and reproduce results | report: Running the Code and Reproducing the Results; `README.md` §4 | done |
| R15 | LaTeX (guidelines §3.6) | `docs/final_report/main.tex`, built by GitHub Actions | done |
| R16 | One submission by the lead, file names starting with F26-13 | uploaded by the group lead | — |
| R17 | Able to explain the work | `project-division/Project-Division-Phase-6.md`; reasoning in `docs/decision_log.md` | — |
