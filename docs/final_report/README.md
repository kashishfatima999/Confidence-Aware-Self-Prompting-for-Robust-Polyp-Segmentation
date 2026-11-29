# Project 6 Final Report (LaTeX Source Infrastructure)

**Project:** Confidence-Aware Self-Prompting for Robust Polyp Segmentation Under Image and Domain Shifts  
**Course:** AI2002 Artificial Intelligence (BDS-5A), FAST-NUCES Lahore · Fall 2026  
**Format:** IEEE Conference 2-Column Format (`IEEEtran.cls`)  
**Document Architecture & Integration Lead:** Kashish Fatima (24L-2605)  

---

## 1. Directory Structure & Modular File Ownership

The final report is organized into modular files. Each team member is responsible for authoring and maintaining their allocated `.tex` files, diagrams, and supporting technical assets, with Kashish Fatima managing overall integration, CI builds, and submission consistency:

```
docs/final_report/
├── main.tex                 # Master assembly document & document configuration (Lead: Kashish Fatima)
├── references.bib           # Verified BibTeX literature database (Lead: Kashish Fatima)
├── README.md                # Documentation and author guidelines
├── sections/                # Modular LaTeX sections
│   ├── abstract.tex         # Abstract (Kashish Fatima)
│   ├── introduction.tex     # Introduction & clinical motivation (Kashish Fatima)
│   ├── related_work.tex     # Literature survey (Kashish Fatima)
│   ├── data.tex             # Datasets & verification protocol (Khushbakht Sohail)
│   ├── methodology.tex      # System architecture & CASP algorithm (Zahra Saeed)
│   ├── implementation.tex   # Implementation steps & workflow (Zahra Saeed)
│   ├── experimental_setup.tex # Metrics & bootstrap evaluation protocol (Kashish Fatima)
│   ├── results.tex          # Headline comparative performance (Zahra Saeed)
│   ├── ablation.tex         # Component isolation & seed 43 replication (Zahra Saeed)
│   ├── error_analysis.tex   # Oracle gap & SAM 2 AUROC analysis (Zahra Saeed)
│   ├── demo.tex             # Interactive web application (Khushbakht Sohail)
│   ├── reproducibility.tex  # Running the code & reproducing the results (Zahra Saeed)
│   ├── challenges.tex       # Engineering hurdles & mitigations (Zahra Saeed)
│   ├── limitations.tex      # Study boundaries & detector ceiling (Zahra Saeed)
│   ├── conclusion.tex       # Conclusions & future research (Kashish Fatima)
│   └── team_contributions.tex # Factual team contributions & Phase 6 ownership (All / Kashish Fatima)
├── figures/                 # Report figures, charts, and diagrams
└── appendix/                # Supplementary tables and verification logs
    └── tables.tex           # Subgroup bias & corruption tables (Khushbakht Sohail)
```

---

## 2. Section Ownership and Responsibilities

Report maintenance follows this allocated ownership structure:

### Kashish Fatima — 24L-2605 (Group Lead)
- Master LaTeX document configuration, typography, preamble, and package management (`main.tex`).
- Automated continuous integration PDF compilation workflow (`.github/workflows/build_final_report.yml`).
- Abstract (`sections/abstract.tex`).
- Introduction and clinical motivation (`sections/introduction.tex`).
- Related work (`sections/related_work.tex`).
- Experimental setup, evaluation metrics, confidence intervals, and execution matrix (`sections/experimental_setup.tex`).
- Conclusion and clinical takeaways (`sections/conclusion.tex`).
- Final report integration, cross-referencing, multi-section consistency audits, and submission package management.

### Khushbakht Sohail — 24L-2604
- Datasets and preprocessing section (`sections/data.tex`).
- Data-pipeline flowchart diagram and corruption samples (`Fig. 2`, `corruption_examples.png`, `phase4_error_taxonomy.png`).
- Detector characterization and baseline benchmark descriptions.
- Subgroup bias evaluation section and covariate analysis.
- Interactive demo section, deployment architecture, and smoke test assets (`sections/demo.tex`, `Fig. 6`).
- Detailed appendix tables for corruption metrics and subgroup analysis (`appendix/tables.tex`).

### Zahra Saeed — 24L-2512
- System architecture vector diagram and CASP flowchart (`Fig. 1`).
- Methodology section, formal CASP mathematical formulation, and Fallback Rule $F$ (`sections/methodology.tex`).
- Primary experimental results and paired comparison analysis (`sections/results.tex`, `Fig. 2`, `Fig. 3`).
- Ablation studies, threshold sensitivity, and second-seed stability (`sections/ablation.tex`).
- Error analysis, failure taxonomy, and candidate-band AUROC discrimination (`sections/error_analysis.tex`, `Fig. 4`, `Fig. 5`).
- Practical challenges and engineering log (`sections/challenges.tex`).
- Limitations and bounds on proposal quality (`sections/limitations.tex`).

---

## 3. Team Responsibilities: Historical Technical Work (Phases 2–5)

To maintain academic integrity, historical technical work is documented separately from Phase 6 report authorship:

### Kashish Fatima (Group Lead, 24L-2605)
- **Phase 2:** Repository architecture, CI workflows, Kvasir-SEG preprocessing pipeline (`prepare_kvasir.py`), shared processing library (`common.py`), dataset splits, verification reports, tests, and submission package.
- **Phase 3:** Evaluation harness (`metrics.py`, `summarize.py`), experiment configs, full Colab GPU execution on Oct 15–16 (YOLOv8-m training, cache generation across datasets, runs $B, T, O, C, C_{\text{all}}, C_{\text{noiter}}$, validation grid sweeps), result tables compilation, and initial report draft.
- **Phase 4:** Planning, decision log governance (DL-39, DL-40), pull-request reviews, and consolidation of paired bootstrap metric tables.
- **Phase 5:** Co-development of Fallback Rule $F$ (DL-44) and candidate box AUROC protocol (DL-45); authored decision logs DL-44 through DL-47; authored Section 1 experimental results and paired difference analyses; report assembly, PDF compilation, and submission verification.

### Khushbakht Sohail (Member 2, 24L-2604)
- **Phase 2:** CVC-ClinicDB external dataset preprocessing pipeline (`prepare_clinicdb.py`), verification, and exploratory statistics.
- **Phase 3:** Baseline detector characterization, training curves, and baseline report text.
- **Phase 4:** Subgroup bias analysis across polyp size, image brightness, contrast, polyp count, and corruptions; generation of bias CSV tables and summary plots; qualitative example selection (DL-43).
- **Phase 5:** Interactive Gradio demo development (`app/app.py`), ZeroGPU deployment on Hugging Face Spaces, mocked SAM 2 unit test suite (`tests/test_app_logic.py`), error taxonomy visualization, and authoring of report §2 and §4.

### Zahra Saeed (Member 3, 24L-2512)
- **Phase 2:** Baseline code inspection, environment sanity checks, model checkpoints, and synthetic corruption dataset generation (`make_corruptions.py`).
- **Phase 3:** SAM 2 wrapper development (`sam2_prompter.py`), CASP v1 prompt refinement logic (`refine.py`), and report methodology/ablation drafting.
- **Phase 4:** Non-parametric paired bootstrap confidence intervals, image-level failure taxonomy, error analysis, and Phase 4 submission package.
- **Phase 5:** Candidate box AUROC discrimination analysis (`filter_analysis.py`), execution of Colab training for detector seed 43 (`seed_compare.py`), theoretical derivation of SAM 2 class-agnosticism, Bayes fallback rationale, and Phase 5 notebook authoring (`07_phase5_analysis.ipynb`).

---

## 4. Maintenance Guidelines for Teammate Updates

To protect section ownership and prevent merge collisions:
1. Each member updates only their assigned `.tex` files and associated figures.
2. Do not overwrite another member's section or revert changes from their earlier commits.
3. Kashish Fatima coordinates structural changes to `main.tex`, `references.bib`, and shared packages.
4. All section files are compiled together through `main.tex` and tested via automated CI.

---

## 5. Automated PDF Compilation

Pushing commits to branch `kashish-phase6` triggers `.github/workflows/build_final_report.yml` on GitHub Actions, which compiles `main.tex` into `F26-13.pdf` using TeX Live and publishes it as a downloadable artifact.
