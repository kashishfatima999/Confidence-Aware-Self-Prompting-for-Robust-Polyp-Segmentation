# Confidence-Aware Self-Prompting for Robust Polyp Segmentation Under Image and Domain Shifts

[![CI](https://github.com/kashishfatima999/Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/kashishfatima999/Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation/actions/workflows/ci.yml)

AI2002 Artificial Intelligence (BDS-5A), FAST-NUCES Lahore, Fall 2026. Group **F26-13**, Track A (Research & Development). Instructor: Dr. Hajra Waheed.

| Member | ID | Main work across the project |
|---|---|---|
| Kashish Fatima (lead) | 24L-2605 | Repository, Kvasir-SEG pipeline, shared helpers, tests and CI, evaluation harness, Phase 3 Colab runs, LaTeX report setup, submissions |
| Khushbakht Sohail | 24L-2604 | CVC-ClinicDB pipeline, dataset statistics, detector and baseline, metrics and bias check, hosted demo |
| Zahra Saeed | 24L-2512 | Environment and baseline review, corruption set, SAM 2 wrapper and CASP method, comparison and error analysis, box-level analysis and fallback rule, second detector seed |

**Final deliverables**

| | |
|---|---|
| Final report (PDF) | [`docs/submissions/phase6/F26-13.pdf`](docs/submissions/phase6/F26-13.pdf) · LaTeX source in [`docs/final_report/`](docs/final_report/) |
| Trained detectors | [Release `v1.0`](https://github.com/kashishfatima999/Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation/releases/tag/v1.0): `yolov8m_kvasir_s42_best.pt`, `yolov8m_kvasir_s43_best.pt` |
| Live demo | [Hugging Face Space](https://huggingface.co/spaces/sugarrmelonnnnn/casp-polyp-segmentation) |
| Requirements checklist | [`docs/requirements/phase6_requirements.md`](docs/requirements/phase6_requirements.md) |

## 1. The idea

Automatic polyp segmentation in colonoscopy images matters because a missed or badly outlined polyp is a missed lesion. The YOLO-SAM 2 pipeline (Mansoori et al., 2024) detects a polyp with YOLOv8 and gives the detected box to a frozen SAM 2 as a prompt, and SAM 2 draws the mask. The mask is only as good as the box, and a box below the detector's confidence threshold never reaches SAM 2 at all.

**CASP (confidence-aware self-prompting)** uses the detector's confidence: confident boxes go to SAM 2 as they are, very weak ones are dropped, and uncertain ones (0.25–0.6) are refined with extra candidate prompts, a self-prompting step and an acceptance check.

```
Baseline B   YOLOv8-m ──boxes ≥ 0.5──────────────────────────────────▶ SAM 2 ──▶ mask
CASP C       YOLOv8-m ──boxes + confidence──▶ gate ──▶ refine uncertain boxes ──▶ SAM 2 ──▶ mask
```

Both are tested on held-out Kvasir-SEG images, on CVC-ClinicDB (another hospital, never trained on) and on nine blurred, darkened and noisy copies of the Kvasir-SEG test set.

**What we found.** CASP beats the baseline everywhere, but a control that only lowers the threshold to 0.25 (T) does as well: the whole gain is recall from the lower threshold. SAM 2's own quality score cannot tell a polyp box from a false one (AUROC ≈ 0.5), while image context can, which gives a simple **fallback rule F**: use the uncertain boxes only when the image has no box ≥ 0.5. F keeps the recall and halves the false boxes on the unseen hospital. All of this holds for a second, independently trained detector.

| Per-image Dice (missed = 0) | Kvasir-SEG test (200) | CVC-ClinicDB (612) |
|---|---|---|
| B: YOLOv8-m ≥ 0.5 → SAM 2 (baseline) | 0.831 (18 missed) | 0.677 (144 missed) |
| T: threshold 0.25 only | 0.893 (1) | 0.760 (75) |
| C: CASP v1 | 0.891 (1) | 0.757 (75) |
| F_T: fallback rule | 0.895 (1) | 0.756 (75) |
| O: ground-truth boxes → SAM 2 | 0.952 (0) | 0.945 (0) |

## 2. Datasets

| Dataset | Role | Size | Source |
|---|---|---|---|
| Kvasir-SEG (Jha et al., 2020) | train / val / test = 700 / 100 / 200 | 1,000 images with masks | https://datasets.simula.no/kvasir-seg/ (Kaggle copy by the author: `debeshjha1/kvasirseg`) |
| CVC-ClinicDB (Bernal et al., 2015) | external test set only | 612 frames with masks, 384 × 288 | https://polyp.grand-challenge.org/CVCClinicDB/ (Kaggle mirror `balraj98/cvcclinicdb`) |
| Kvasir-SEG corrupted (ours) | image-shift test set | 9 settings × 200 test images | built by `src/data/make_corruptions.py` |

Both datasets are for research and educational use and are **not** stored in this repository. `docs/data_report.md` records the source, date, size and every number produced by the preprocessing.

## 3. Setup

**CPU environment** (data preparation, analysis, tests). Python 3.12; about 500 MB of disk.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows; use .venv/bin/python elsewhere
.venv/Scripts/python -m unittest discover -s tests          # 100 tests, a few seconds, no data or GPU needed
```

**GPU environment** (training, detection, SAM 2 runs). Google Colab with a T4 runtime. The notebooks install `requirements-colab.txt` (Ultralytics, SAM 2 pinned by commit) and leave Colab's own numpy, Pillow and OpenCV untouched. `docs/setup_guide.md` explains each step and lists the problems we hit and how they were solved.

**Model files.**

| File | What | Where |
|---|---|---|
| `yolov8m_kvasir_s42_best.pt` | YOLOv8-m trained on Kvasir-SEG, seed 42 (used for all main results) | [Release v1.0](https://github.com/kashishfatima999/Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation/releases/tag/v1.0) |
| `yolov8m_kvasir_s43_best.pt` | the same recipe with seed 43 (replication) | [Release v1.0](https://github.com/kashishfatima999/Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation/releases/tag/v1.0) |
| `sam2_hiera_large.pt` | SAM 2 Hiera-L, used frozen | official checkpoint: https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt |

Put them in `weights/` (not tracked by git). The commands below assume `weights/best.pt` for the seed-42 detector.

## 4. Running the pipeline

**Step 1: data** (CPU). Download the datasets into `data/raw/` as below, then:

```bash
# Kvasir-SEG unzipped so that data/raw/kvasir-seg/Kvasir-SEG/images/ exists
python src/data/prepare_kvasir.py --raw data/raw/kvasir-seg/Kvasir-SEG
# CVC-ClinicDB: the PNG/ folder of the Kaggle mirror at data/raw/cvc-clinicdb/PNG/
python src/data/prepare_clinicdb.py
# the nine corrupted copies of the Kvasir-SEG test split
python src/data/make_corruptions.py
```

Each script checks its input (counts, pairing, sizes, readability, empty masks) and stops before writing anything if a check fails. Outputs go to `data/processed/<dataset>/` with a `reports/verification.json`. The split files in `splits/` are reused, so every machine gets the same split.

**Step 2: detector, detections and SAM 2 runs** (GPU). The simplest way is `notebooks/04_phase3_colab.ipynb` on Colab (*Run all*): it downloads and prepares both datasets, trains or reuses the detector, builds the detection caches and runs every pipeline on every test set, saving each finished run to Google Drive so a disconnect only loses the run in progress. `notebooks/08_phase5_seed43_colab.ipynb` repeats this for the second seed. The individual commands are:

```bash
python src/train_yolo.py                                          # recipe: configs/yolo_train.yaml
python src/pipeline/detect.py --weights weights/best.pt --dataset kvasir_test
python src/pipeline/run_experiment.py --config configs/experiments/casp.yaml --dataset kvasir_test
```

`--dataset` is `kvasir_val`, `kvasir_test`, `clinicdb` or `kvasir_corrupted/<setting>` (e.g. `kvasir_corrupted/blur_s1`). `--config` is one of `configs/experiments/`: `baseline` (B), `threshold_only` (T), `casp` (C), `casp_all`, `casp_noiter`, `oracle` (O). Each run writes `runs/<name>/<dataset>/per_image.csv`, `detections.jsonl` and `summary.json`.

**Step 3: tables and analysis** (CPU, minutes). With the run folders in `runs/` (ours are in the project Drive, `MyDrive/F26-13/runs_phase3/` and `runs_phase5_s43/`):

```bash
python src/eval/summarize.py                       # -> docs/tables/phase3/results.{csv,md}
python src/eval/compare.py --runs runs             # paired comparisons     -> docs/tables/phase4/
python src/eval/error_analysis.py --runs runs      # failure taxonomy       -> docs/tables/phase4/
python src/eval/bias_check.py --runs runs          # subgroup analysis      -> docs/tables/phase4/, docs/figures/
python src/eval/filter_analysis.py --runs runs     # box signals, rule F    -> docs/tables/phase5/
python src/eval/seed_compare.py --s42 runs --s43 runs/runs_phase5_s43   # seed 42 vs 43
```

`notebooks/06_phase4_analysis.ipynb` and `notebooks/07_phase5_analysis.ipynb` run the same steps and draw the figures; notebook 07 first checks that the committed Phase 4 tables are reproduced byte for byte.

**Demo.** Live at the [Hugging Face Space](https://huggingface.co/spaces/sugarrmelonnnnn/casp-polyp-segmentation). To run it locally (see `app/README.md`):

```bash
python -m pip install -r app/requirements.txt
set YOLO_WEIGHTS=weights\best.pt                  # Windows; use export elsewhere
set SAM2_CHECKPOINT=weights\sam2_hiera_large.pt
python app/app.py
```

**Report.** `cd docs/final_report && latexmk -pdf main.tex`. GitHub Actions builds the PDF on every change to the report.

## 5. Where to find things

| You want | Look at |
|---|---|
| The final report and its source | `docs/submissions/phase6/F26-13.pdf`, `docs/final_report/` |
| Each phase's report and notebook as handed in | `docs/submissions/phase2/` to `phase6/` |
| Results tables and figures | `docs/tables/phase3/`, `phase4/`, `phase5/`; `docs/figures/` |
| Every number about the data | `docs/data_report.md` |
| Why each choice was made, with alternatives and evidence | `docs/decision_log.md` |
| Environment setup, problems faced, the baseline's code issues | `docs/setup_guide.md` |
| The course requirements and how each is met | `docs/requirements/` |
| Who did what in each phase | `project-division/Project-Division-Phase-2.md` to `Project-Division-Phase-6.md` |
| The approved proposal | `docs/proposal/F26-13_Project_Proposal.pdf` |

## 6. Repository layout

```
.
├── app/                          Gradio demo (B, T, C, F side by side) and its requirements
├── configs/                      dataset configs, YOLO recipe, experiments/*.yaml (one per pipeline)
├── docs/
│   ├── final_report/             LaTeX source of the final report
│   ├── submissions/phase2..6/    what was handed in for each phase
│   ├── tables/, figures/         every result table and figure, one folder per phase
│   └── decision_log.md, data_report.md, setup_guide.md, requirements/, proposal/
├── notebooks/                    02 statistics, 03 smoke test, 04 Phase 3 runs (Colab), 05 Kaggle driver,
│                                 06 Phase 4 analysis, 07 Phase 5 analysis, 08 seed-43 runs (Colab)
├── project-division/             each phase's division of work
├── splits/                       kvasir_{train,val,test}.txt: the fixed split
├── src/
│   ├── data/                     prepare_kvasir.py, prepare_clinicdb.py, make_corruptions.py, common.py
│   ├── pipeline/                 detect.py, sam2_prompter.py, refine.py (CASP), run_experiment.py
│   ├── eval/                     metrics, summarize, compare, error_analysis, bias_check, filter_analysis, seed_compare
│   └── train_yolo.py
├── tests/                        100 tests, run by CI on every push
├── requirements.txt              CPU environment
├── requirements-colab.txt        model packages for Colab
├── data/, runs/, weights/        not in git: datasets, run outputs, checkpoints
└── external/                     not in git: clone of the baseline repository, for reading only
```

## 7. How we keep this reproducible

- **Raw data is never edited.** Everything derived lives in `data/processed/`.
- **One split, committed.** `splits/` is the only split anyone uses; the tests fail if it changes.
- **One detection cache per dataset.** Every pipeline reads the same YOLO detections, so differences come only from the prompting rule.
- **Numbers come from files.** Every table is written by a script from the saved run files; the reports quote the tables.
- **Nothing is tuned on the test sets.** Thresholds were chosen on the Kvasir-SEG validation split; the fallback rule uses only existing thresholds.
- **Every choice is logged.** `docs/decision_log.md` records each decision with the alternatives, the reason and the evidence.
- **The baseline is cited, not copied.** Its repository has no license, so all our code is written from scratch.
- **Tests on every push**, and one branch per member merged into `main` by pull request.

## 8. Status

| Phase | Content | State |
|---|---|---|
| 1 | Problem definition and proposal | done |
| 2 | Data acquisition, cleaning, split, YOLO format, environment, image-shift set | done; submitted |
| 3 | Baseline, YOLO training, CASP v1 | done; submitted |
| 4 | Metrics, paired comparison, error taxonomy, bias check | done; submitted |
| 5 | Output analysis, fallback rule F, second detector seed, hosted demo | done; submitted |
| 6 | Final LaTeX report, model release, documentation | done (`docs/submissions/phase6/`) |

## 9. References

1. M. Mansoori et al. *Self-Prompting Polyp Segmentation in Colonoscopy using Hybrid YOLO-SAM 2 Model.* arXiv:2409.09484, 2024. Code: https://github.com/sajjad-sh33/YOLO_SAM2 (commit `d86e375`, no license).
2. N. Ravi et al. *SAM 2: Segment Anything in Images and Videos.* arXiv:2408.00714, 2024.
3. D. Jha et al. *Kvasir-SEG: A Segmented Polyp Dataset.* MMM 2020, pp. 451–462. arXiv:1911.07069.
4. J. Bernal et al. *WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians.* Computerized Medical Imaging and Graphics 43:99–111, 2015. (CVC-ClinicDB)
5. A. Kirillov et al. *Segment Anything.* ICCV 2023.
6. G. Jocher et al. *Ultralytics YOLOv8.* https://github.com/ultralytics/ultralytics
7. Y. Ovadia et al. *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift.* NeurIPS 2019.
8. C. Elkan. *The Foundations of Cost-Sensitive Learning.* IJCAI 2001.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The datasets, the model checkpoints from third parties and the baseline repository keep their own terms and are not part of this license.
