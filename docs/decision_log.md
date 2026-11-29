# F26-13 — Decision Log

**Project:** Confidence-Aware Self-Prompting for Robust Polyp Segmentation Under Image and Domain Shifts

Every decision, judgment call and methodological choice in this project is recorded here, with the date, the alternatives that were considered, the reason, and the evidence. The final report's methodology and "challenges faced" sections are written from this file. Nothing in this log is deleted; a reversed decision gets a new entry that points back to the old one.

**How to add an entry.** Copy the template, give it the next `DL-` number, and add a line to the change log at the end. Do this in the same commit as the change it describes.

```
### DL-NN — Short title
- **Date:** YYYY-MM-DD   **Owner:** Member N
- **Decision:** what was decided, in one or two sentences.
- **Alternatives considered:** what else could have been done.
- **Reason / evidence:** why this option, with numbers or file references.
- **Status:** proposed | accepted | implemented | superseded by DL-MM
- **Affects:** files, scripts or report sections.
```

Status meanings: *proposed* = suggested, not yet agreed by the group; *accepted* = agreed; *implemented* = in the code and data; *superseded* = replaced by a later entry.

---

## Part A — Data and preprocessing

### DL-01 — Raw downloads are never modified
- **Date:** 2026-10-06   **Owner:** Member 1
- **Decision:** Every dataset is kept exactly as downloaded in `data/raw/`. All cleaning writes to `data/processed/`. Images are copied into split folders, never moved.
- **Alternatives considered:** Clean in place (what the baseline's `Creat_YAML.py` does: it moves the original images into train/valid folders).
- **Reason / evidence:** In-place cleaning destroys the download, so a mistake cannot be undone and the pipeline cannot be re-run from scratch. Keeping the raw copy also lets us prove the processed data is derived from it (see `docs/data_report.md` §1.6: all 1,000 processed images are byte-identical to the raw files; the zip's SHA-256 is unchanged after processing).
- **Status:** implemented
- **Affects:** `src/data/prepare_kvasir.py`, `docs/data_report.md`

### DL-02 — Kvasir-SEG split: 700 train / 100 val / 200 test, seed 42
- **Date:** proposed 2026-10-06, accepted 2026-10-08   **Owner:** Member 1
- **Decision:** Image ids are sorted alphabetically, shuffled once with `random.Random(42)`, and cut into 700 / 100 / 200. The lists are saved in `splits/kvasir_{train,val,test}.txt` and committed; the script reuses them if they exist.
- **Alternatives considered:**
  1. The paper's 800 / 200 split. Not reproducible: the baseline code takes the first 800 files of an unsorted `glob` with no seed, so its exact membership is unknown.
  2. A stratified split by polyp size or number of polyps. Rejected for now as added complexity; the random split's imbalance is small (see evidence) and is recorded rather than corrected.
  3. No separate validation split. Rejected: the confidence threshold for "uncertain" detections must be chosen on data that is not the test set.
- **Reason / evidence:** 200 test images keep the 20% test fraction of the paper so test-set size is comparable. Sorting before shuffling makes the split depend only on the seed, not on file-system order. Verified on 2026-10-07: no image in two splits, all 1,000 ids covered, regenerating from seed 42 reproduces the saved files exactly. Mean polyp area is 14.72% (train), 18.17% (val), 16.36% (test) of the image: the validation split has somewhat larger polyps on average because the split is not stratified.
- **Status:** accepted by Member 1 on 2026-10-08 and implemented; Members 2 and 3 use the saved files and must not create their own split.
- **Affects:** `splits/`, `src/data/prepare_kvasir.py`, `docs/data_report.md` §1.5

### DL-03 — CVC-ClinicDB is an external test set only
- **Date:** 2026-10-06   **Owner:** Member 2 (decision shared by the group)
- **Decision:** All 612 CVC-ClinicDB images are used for evaluation only. Nothing is trained or tuned on them.
- **Alternatives considered:** Splitting CVC-ClinicDB into train/test as the paper does (80/20 of the same dataset).
- **Reason / evidence:** The project's question is robustness under domain shift, which needs a dataset the model has never seen. CVC-ClinicDB frames come from video sequences, so a random split would also leak near-identical frames between train and test. Consequence: our CVC-ClinicDB numbers are cross-dataset and are not directly comparable to the paper's in-domain mIoU 0.909 / mDice 0.951.
- **Status:** proposed (to be confirmed by Members 2 and 3)
- **Affects:** `src/data/prepare_clinicdb.py`, `configs/cvc_clinicdb.yaml`, evaluation in Phase 3

### DL-04 — Masks are binarised at 127 and saved as PNG
- **Date:** 2026-10-06, verified 2026-10-07   **Owner:** Member 1
- **Decision:** Each raw mask is converted to greyscale, thresholded (value > 127 = polyp) and saved as a single-channel PNG with values 0 and 255 only.
- **Alternatives considered:** Use the JPG masks as they are, as the baseline's `Test.py` does (`mask / 255` with no threshold).
- **Reason / evidence:** The raw masks are RGB JPGs. Every one of the 1,000 masks contains pixels that are not exactly 0 or 255 (0.73% of all mask pixels). Under `mask / 255` these become values like 0.98 that are neither polyp nor background, which silently distorts Dice/IoU. No raw mask pixel lies between 11 and 244, so a threshold of 127 is unambiguous and any threshold between 11 and 244 would give the same result. PNG is lossless, so the cleaned masks cannot drift again.
- **Status:** implemented
- **Affects:** `src/data/common.py` (`MASK_THRESHOLD`, `load_binary_mask`, `save_binary_mask`), `data/processed/kvasir/masks/`

### DL-05 — Specks: kept in the masks, ignored for boxes
- **Date:** 2026-10-06, counts verified 2026-10-07   **Owner:** Member 1
- **Decision:** A "speck" is a connected region (8-connectivity) smaller than 0.05% of the image area (`MIN_COMPONENT_AREA_FRACTION = 0.0005`). Specks stay in the saved masks but are skipped when bounding boxes are derived.
- **Alternatives considered:**
  1. Remove specks from the masks too. Rejected: that changes the ground truth we evaluate against, and the effect of 143 tiny regions on Dice/IoU is negligible.
  2. Keep a box for every region including specks. Rejected: YOLO would be trained to detect compression noise, and the official box file shows exactly this problem (DL-06, group B).
  3. A different size threshold. 0.05% was chosen after inspecting the component sizes: the 143 specks are all far below it and no real polyp region is near it. The threshold is a named constant so it can be changed and the data regenerated.
- **Reason / evidence:** 143 specks were found across the 1,000 masks; none is a polyp.
- **Status:** implemented
- **Affects:** `src/data/common.py` (`mask_to_boxes`), labels, `docs/data_report.md` §1.3

### DL-06 — YOLO boxes are derived from the masks, not taken from the official box file
- **Date:** 2026-10-06, evidence confirmed 2026-10-07   **Owner:** Member 1
- **Decision:** One box per connected polyp region (above the speck size) is computed from the cleaned mask. The official `kavsir_bboxes.json` is kept only for comparison.
- **Alternatives considered:** Use the official boxes as labels, as the baseline does.
- **Reason / evidence:**
  1. The official file is wrong for 18 of 1,000 images. Group A (10 images): the official box starts at pixel (0, 0) and covers 82–100% of the frame while the polyp region covers 46–90%; extent IoU with the mask-derived box is 0.46–0.90. Group B (8 images): the official file has one extra box around a speck. Full list in `docs/data_report.md` §1.4 and `data/processed/kvasir/reports/box_comparison.csv`.
  2. CVC-ClinicDB ships masks only, so deriving boxes from masks is the only way to give both datasets the same box definition.
  3. On the other 982 images the two sources agree (mean extent IoU 0.987 over all 1,000), so nothing is lost.
- **Status:** implemented
- **Affects:** labels in `data/processed/kvasir/labels/`, `docs/data_report.md` §1.3–1.4

### DL-07 — Box coordinate convention
- **Date:** 2026-10-06, measured 2026-10-07   **Owner:** Member 1
- **Decision:** Everywhere in our code a box is `(xmin, ymin, xmax, ymax)` in pixels with `xmax`/`ymax` exclusive, so a full-image box is `(0, 0, width, height)`. YOLO labels are `class x_center y_center width height`, normalised to 0..1, with class 0 = polyp.
- **Alternatives considered:** Inclusive maxima (last pixel index), which is what the official box file appears to use.
- **Reason / evidence:** Exclusive maxima are what `cv2.connectedComponentsWithStats` returns (`x + w`), so no ±1 adjustments are needed. Measured on the 982 agreeing images: the official `xmin`/`ymin` is 1 px smaller than ours in 957 / 926 cases, and the official `xmax`/`ymax` equals ours in 959 cases and is 1 px smaller in 23 (all at the image border). So the official file agrees with ours to within 1 px per side; the difference does not affect our labels because they come from the masks. Round-trip check: converting every label back to pixels matches the mask box within 0.001 px.
- **Status:** implemented
- **Affects:** `src/data/common.py` (`box_to_yolo`, `write_yolo_label`, `box_iou`)

### DL-08 — Criterion for "official box agrees with mask box"
- **Date:** 2026-10-07   **Owner:** Member 1
- **Decision:** For the comparison report only, an image "agrees" when the IoU between the extent of all official boxes and the extent of all mask-derived boxes is ≥ 0.9 **and** the number of boxes is equal.
- **Alternatives considered:** Per-box matching (Hungarian assignment). Rejected as unnecessary: 952 images have one polyp, and the extent comparison already isolates the two failure modes.
- **Reason / evidence:** The threshold 0.9 separates the data cleanly: 982 images have IoU ≥ 0.985, the 10 group-A images have IoU ≤ 0.8952. This is a reporting judgment call; it does not change any label.
- **Status:** implemented
- **Affects:** `src/data/prepare_kvasir.py` (`BOX_AGREEMENT_IOU`), `reports/box_comparison.csv`

### DL-09 — No resizing or augmentation during preprocessing
- **Date:** 2026-10-07   **Owner:** Member 1
- **Decision:** Processed images and masks keep their original resolution (333 distinct sizes, 332–1920 × 352–1072 px). Resizing is left to YOLO (on load) and SAM 2 (internally); evaluation is done at the original mask resolution.
- **Alternatives considered:** Resize everything to a fixed size (e.g. 640×640) in preprocessing.
- **Reason / evidence:** Resizing masks changes the ground truth (interpolation at the boundary) and would make our Dice/IoU not comparable with the dataset's intended evaluation. Augmentation belongs to training (Phase 3) and must never touch the val/test splits.
- **Status:** implemented
- **Affects:** `data/processed/kvasir/`, evaluation code in Phase 3

### DL-10 — Verification report instead of a notebook
- **Date:** 2026-10-06   **Owner:** Member 1
- **Decision:** `prepare_kvasir.py` writes `verification.json` and `box_comparison.csv`; the planned `01_kvasir_checks.ipynb` is dropped.
- **Alternatives considered:** A Jupyter notebook with the same checks.
- **Reason / evidence:** A script re-runs identically on every machine; the JSON is the single source for the numbers in the data report. Notebook outputs go stale and bloat git diffs.
- **Status:** implemented
- **Affects:** `project-division/Project-Division-Phase-2.md` task 1.3, `docs/data_report.md`

### DL-11 — Checks are done before any output is written
- **Date:** 2026-10-07   **Owner:** Member 1
- **Decision:** `verify_raw()` fully decodes every image and mask, checks pairing, sizes and empty masks, and stops with a list of problems before the processing loop starts. The first version only checked image headers.
- **Alternatives considered:** Keep the lighter header check and rely on the processing loop to catch bad files.
- **Reason / evidence:** The processing loop deletes the previous output first, so a failure half-way leaves a partial dataset. Full decoding costs about 30 s for Kvasir-SEG. Result on 2026-10-07: 0 unreadable files, 0 empty masks, both recorded in `verification.json`.
- **Status:** implemented
- **Affects:** `src/data/prepare_kvasir.py`

## Part B — Repository, environment and tooling

### DL-12 — Repository layout and what git ignores
- **Date:** 2026-10-06, implemented 2026-10-07   **Owner:** Member 1
- **Decision:** `data/`, `weights/`, `external/`, `runs/` and `.venv/` are git-ignored, with root-anchored patterns (`/data/` etc.). Small derived files (`splits/`, `configs/`, reports in `docs/`) are committed. The two PDFs stay in the repository root. Empty folders are not created in advance.
- **Alternatives considered:** Un-anchored `data/` pattern (first version). Rejected after it was found to also ignore `src/data/`. PDFs in `docs/` (first plan). Reverted because the group had already committed them at the root.
- **Reason / evidence:** Datasets and weights are too large for GitHub and CVC-ClinicDB is research-use only. The split and config files are what makes results reproducible, so they must be in git. Git does not track empty folders, so creating them adds nothing.
- **Status:** implemented
- **Affects:** `.gitignore`, `project-division/Project-Division-Phase-2.md` §4

### DL-13 — Local environment: Python 3.12 virtual environment on D:, pinned versions
- **Date:** 2026-10-07   **Owner:** Member 1
- **Decision:** Preprocessing runs locally (CPU) in `.venv/` created with Python 3.12.10, with `numpy==2.5.3`, `Pillow==12.3.0`, `opencv-python-headless==5.0.0.93`. Model packages (ultralytics, torch, SAM 2) are installed only on Colab/Kaggle, by Member 3.
- **Alternatives considered:** Install everything locally. Rejected: no NVIDIA GPU on the local machine and the C: drive is nearly full. Conda. Rejected: larger footprint, not needed for three packages.
- **Reason / evidence:** The pinned versions are the ones the data was actually produced with, so anyone can rebuild identical outputs. The environment is 191 MB / 2,497 files and lives inside the project folder on D:.
- **Status:** implemented
- **Affects:** `requirements.txt`, `docs/data_report.md` §1.7

### DL-14 — Download provenance
- **Date:** 2026-10-07   **Owner:** Member 1
- **Decision:** Every download is recorded with URL, date, byte size and SHA-256 in the data report, and the archive is kept next to the extracted files.
- **Alternatives considered:** Record only the URL.
- **Reason / evidence:** The hash proves which exact file the results come from. Kvasir-SEG: 46,227,172 bytes, SHA-256 `03b30e21…3478f7`, downloaded 2026-10-07. Practical note: Git Bash `curl` on Windows rejects the certificate of `datasets.simula.no`; the Windows system `curl.exe` works.
- **Status:** implemented
- **Affects:** `docs/data_report.md` §1.1

### DL-15 — YOLO dataset config uses a path that must be set per machine
- **Date:** 2026-10-07   **Owner:** Member 1
- **Decision:** `configs/kvasir.yaml` has `path: data/processed/kvasir` with a comment that it must be replaced by the absolute location on the training machine.
- **Alternatives considered:** Hard-code a Colab path. Rejected: it would be wrong for everyone else.
- **Reason / evidence:** Ultralytics can resolve a relative `path` against its own datasets directory rather than the repository, which fails with "images not found". Labels are found by replacing `images` with `labels` in the folder path, which is why the processed layout is `images/<split>` and `labels/<split>`.
- **Status:** implemented; not yet loaded by Ultralytics (first test is Member 3's smoke test)
- **Affects:** `configs/kvasir.yaml`

### DL-16 — The baseline repository is cited, not copied
- **Date:** 2026-10-06   **Owner:** Member 3 (decision shared by the group)
- **Decision:** `sajjad-sh33/YOLO_SAM2` is cloned into the git-ignored `external/` folder for reading and smoke tests. None of its files are copied into our repository; all preprocessing, evaluation and refinement code is written by us and the baseline is cited.
- **Alternatives considered:** Fork the repository and fix its scripts.
- **Reason / evidence:** The repository has no license, so redistribution is not permitted. Its scripts also do not run as published (`!mkdir` notebook syntax in a `.py` file, `/`-split paths, indentation errors and missing imports in `Test.py`), so rewriting is cheaper than fixing.
- **Status:** accepted
- **Affects:** `external/`, `docs/setup_guide.md`

### DL-17 — The baseline's shipped YOLO weights are for smoke tests only
- **Date:** 2026-10-06   **Owner:** Member 3 (decision shared by the group)
- **Decision:** `YOLO_Checkpoints/Kvasir_yolov8m.pt` from the baseline may be used to check that the pipeline runs. All reported results use a YOLO model we train on our own train split.
- **Alternatives considered:** Use the shipped weights for the baseline numbers.
- **Reason / evidence:** The split those weights were trained on is unknown, so our test images may be in their training set (data leakage). The paper and the code also disagree on the model (paper: YOLOv8-m, image size 680; README: `yolov8l.pt`, 640, 50 epochs; shipped: yolov8m).
- **Status:** accepted
- **Affects:** Phase 3 training and evaluation

## Part C — Evaluation plan (recorded now, applied in Phases 3–4)

### DL-18 — Missed polyps count against the score
- **Date:** 2026-10-06   **Owner:** group
- **Decision:** An image with no detection is scored as an empty prediction (Dice = IoU = 0 for that image, and it adds to the union in pooled metrics).
- **Alternatives considered:** Skip such images, as the baseline's `Test.py` does (nothing is added to intersection or union).
- **Reason / evidence:** Skipping hides missed polyps, which are exactly the uncertain cases this project is about. Consequence: our baseline numbers may be lower than the paper's and this must be stated next to every table.
- **Status:** accepted
- **Affects:** evaluation code in Phase 3

### DL-19 — Report both per-image mean and dataset-pooled Dice/IoU
- **Date:** 2026-10-06   **Owner:** group
- **Decision:** Every results table states which of the two it uses. The paper pools pixels over the whole dataset; we report that for comparability and the per-image mean because it weights small polyps equally.
- **Alternatives considered:** One metric only.
- **Reason / evidence:** Pooled metrics are dominated by large polyps; the per-image mean is the standard in the polyp-segmentation literature and is more sensitive to the uncertain, small cases.
- **Status:** accepted
- **Affects:** evaluation code and all results tables

### DL-20 — Image-shift test set built from the Kvasir test split
- **Date:** 2026-10-06   **Owner:** Member 3
- **Decision:** Blur, brightness/contrast change and Gaussian noise at three strengths are applied to the 200 test images only, giving the "image shifts" promised in the title.
- **Alternatives considered:** Drop image shifts and cover only the dataset shift (CVC-ClinicDB).
- **Reason / evidence:** The approved title promises both kinds of shift. Corruptions never touch training data, so they measure robustness, not learned invariance. To be confirmed with the instructor if in doubt.
- **Parameters (2026-10-09):** blur sigma 1 / 2 / 4 px; brightness/contrast ×0.8 −20, ×0.6 −40, ×0.4 −60 (contrast around the image mean, then a darker shift); Gaussian noise std 10 / 20 / 40 on the 0–255 scale. Output saved as PNG; noise seeded per image so reruns are identical. Masks and labels copied unchanged. Strength 3 was chosen so the polyp is still clearly visible (`docs/figures/corruption_examples.png`).
- **Status:** implemented (`src/data/make_corruptions.py`, `tests/test_make_corruptions.py`); still to be confirmed by the group, and with the instructor if in doubt
- **Affects:** `src/data/make_corruptions.py`, `data/processed/kvasir-corrupted/`

## Part D — Working process

### DL-21 — Git workflow: one branch per member, merged into main
- **Date:** 2026-10-08, revised 2026-10-09   **Owner:** group (originally Member 1; revision written by Member 3)
- **Decision:** Each member works on their own branch created from `main` (for example `member3-zahra`) and opens a pull request into `main` when their part is ready. Another member reads the pull request before it is merged. Before starting new work, a member pulls the latest `main` into their branch so shared files (`src/data/common.py`, `splits/`, `requirements.txt`, this log) stay in step. Every commit is made by a group member by hand, with a short message naming what changed and why. Every change to data, code or decisions gets an entry in this log in the same commit.
- **Alternatives considered:**
  1. One shared `project-divison` branch for all of Phase 2, merged into `main` once at the end (the original version of this entry). Replaced: in practice members merged their own work into `main` as it was finished (for example `prepare_clinicdb.py` is on `main` but not on `project-divison`), so the shared branch fell out of date and caused confusion about where the latest code is.
  2. Everyone commits directly to `main`. Rejected: nobody reviews a change before it reaches the code the others depend on.
- **Reason / evidence:** Each member owns separate files (Member 1: `prepare_kvasir.py`, `common.py`; Member 2: `prepare_clinicdb.py`, statistics notebook; Member 3: `make_corruptions.py`, smoke-test notebook, `setup_guide.md`), so separate branches rarely conflict. Pull requests give a review step and a record of who added what.
- **Status:** accepted (revised 2026-10-09). `project-divison` is no longer used for new work.
- **Affects:** all commits

### DL-22 — Automated tests and continuous integration
- **Date:** 2026-10-08   **Owner:** Member 1
- **Decision:** A `tests/` folder with three test modules, run by GitHub Actions on every push and pull request (`.github/workflows/ci.yml`). The tests use Python's built-in `unittest`, need no extra package and no dataset: the helper tests use tiny synthetic masks, the pipeline test builds a 6-image synthetic Kvasir-style dataset in a temporary folder and runs `prepare_kvasir.py` on it end to end, and the split tests check the committed `splits/` files (sizes, no overlap, sorted, reproducible from seed 42). CI also compiles every Python file and fails if the tests modify `splits/`.
- **Alternatives considered:**
  1. No CI, run tests by hand. Rejected: three people edit the same helpers; a broken `mask_to_boxes` would silently corrupt every label.
  2. `pytest` instead of `unittest`. Rejected for now to keep the dependency list at three packages; the tests are written as `unittest` classes, which `pytest` can also run if the group later prefers it.
  3. Run the real Kvasir-SEG pipeline in CI. Rejected: the dataset is research-use only and 46 MB; it must not be uploaded to GitHub or re-downloaded on every push.
- **Reason / evidence:** 25 tests pass locally in under 3 s. To make the pipeline testable on small data, `--expected-images` became a command-line option of `prepare_kvasir.py` (default stays 1000).
- **Status:** implemented
- **Affects:** `tests/`, `.github/workflows/ci.yml`, `src/data/prepare_kvasir.py`

### DL-23 — README as the entry point for readers and graders
- **Date:** 2026-10-08   **Owner:** Member 1
- **Decision:** `README.md` states the idea and hypothesis, the baseline vs proposed pipeline, the datasets and their terms, the repository layout, the exact commands to reproduce the Kvasir-SEG preparation, the reproducibility rules, the phase status and the references. It links to the data report and this log instead of repeating their numbers.
- **Alternatives considered:** Keep the one-line README and rely on the PDFs. Rejected: the proposal PDF does not describe the repository or how to run anything.
- **Reason / evidence:** The rubric scores "Data Preprocessing / Setup" (15%) and "Documentation" (10%); the README is the first thing an evaluator opens.
- **Status:** implemented
- **Affects:** `README.md`

### DL-24 — CVC-ClinicDB preprocessing and verification
- **Date:** 2026-10-09   **Owner:** Member 2
- **Decision:** Use all 612 CVC-ClinicDB PNG images as an external test-only dataset. Derive binary masks and YOLO bounding boxes using the shared helpers in `src/data/common.py`.
- **Alternatives considered:** Use TIF files, split ClinicDB into training and test sets, or use the raw masks directly without binarisation.
- **Reason / evidence:** PNG Original and Ground Truth folders each contain 612 matching files. All images and masks decoded successfully, filenames and dimensions matched, and all files measured 384×288. Processing produced 612 images, 612 masks, 612 labels and 646 bounding boxes. Mean polyp area was 9.1657%; mask threshold was 127 and the minimum box component area was 0.05% of the image.
- **Status:** implemented; external-test-only decision still requires group confirmation
- **Affects:** `src/data/prepare_clinicdb.py`, `configs/cvc_clinicdb.yaml`, `data/processed/cvc-clinicdb/reports/verification.json`, `docs/data_report.md`

### DL-25 — Dataset statistics and cross-dataset comparison
- **Date:** 2026-10-09   **Owner:** Member 2
- **Decision:** Calculate descriptive statistics for all 1,000 Kvasir-SEG images and all 612 CVC-ClinicDB images using the same analysis procedure. Save the per-image statistics, dataset comparison table, plots and analysis notebook under `notebooks/`. CVC-ClinicDB remains external-test-only.
- **Alternatives considered:**
  1. Compare the Kvasir-SEG test split with the full CVC-ClinicDB dataset. Rejected for the main comparison because the dataset scopes differ.
  2. Report only dataset-level averages without retaining per-image results or plots. Rejected because the underlying measurements and distributions should remain inspectable.
  3. Treat connected mask components as verified individual polyps. Rejected because connected components are only an approximation and may not correspond exactly to distinct polyps.
- **Reason / evidence:** The analysis includes 1,000 Kvasir-SEG images and 612 CVC-ClinicDB images. Mean polyp area was 15.391% for Kvasir-SEG and 9.166% for CVC-ClinicDB; mean brightness was 97.477 and 76.195, respectively; mean grayscale contrast was 59.408 and 54.166 (Colab run of 2026-10-11; the local run of 2026-10-09 gave 97.482 / 59.445 for Kvasir-SEG, a JPEG-decoding difference below 0.1%). Mean bounding-box aspect ratios were 0.982 and 1.163, respectively. These descriptive differences indicate potential cross-dataset variation but do not establish its causes or quantify its effect on model performance.
- **Status:** implemented
- **Affects:** `notebooks/02_dataset_statistics.ipynb`, `docs/tables/dataset_statistics.csv`, `docs/tables/dataset_comparison.csv`, `docs/figures/stats_*.png`, `docs/data_report.md` §3

### DL-26 — Colab environment: Kvasir-SEG from the author's Kaggle copy; model packages in a separate requirements file
- **Date:** 2026-10-09   **Owner:** Member 3
- **Decision:** (1) On Colab, Kvasir-SEG is downloaded from Kaggle `debeshjha1/kvasirseg` (uploaded by the dataset's author). That copy has one box CSV per image instead of `kavsir_bboxes.json`, so the notebook rebuilds the JSON in the official format before running `prepare_kvasir.py`. (2) The model packages are pinned in `requirements-colab.txt` (`ultralytics==8.4.174`, SAM 2 at git commit `2b90b9f`), not in `requirements.txt`; torch and torchvision are Colab's preinstalled 2.11.0+cu130 / 0.26.0+cu130.
- **Alternatives considered:** (1) Upload Member 1's original zip to Google Drive and use it on Colab. Possible, and preferred if the Kaggle copy ever differs; not needed now because the results match. (2) Add the model packages to `requirements.txt`. Rejected: CI installs that file on every push and would download PyTorch, and the local CPU environment does not need it.
- **Reason / evidence:** The official link (`datasets.simula.no/downloads/kvasir-seg.zip`) returned 0 bytes from Colab on 2026-10-09. With the Kaggle copy, `prepare_kvasir.py` verified 1,000 / 1,000 / 1,000, reused the committed split, and reproduced Member 1's numbers exactly (boxes 749 / 107 / 207, 143 specks, mean extent IoU 0.9874). The rebuilt JSON is only used for verification and the box-agreement report; YOLO labels come from the masks (DL-06).
- **Addendum (2026-10-11):** `requirements.txt` must **not** be installed on Colab: upgrading Pillow inside the running kernel breaks later Pillow imports (challenge C7 in `docs/setup_guide.md`). Colab's preinstalled numpy/Pillow/OpenCV are used as they are.
- **Status:** implemented
- **Affects:** `notebooks/03_environment_smoke_test.ipynb`, `requirements.txt`, `requirements-colab.txt`, `docs/setup_guide.md`

### DL-27 — Repository layout for the Phase 2 submission
- **Date:** 2026-10-11   **Owner:** Member 1
- **Decision:** The repository root holds only code, configuration and the entry files (`README.md`, `LICENSE`, `requirements*.txt`, `.gitignore`, `.github/`, `configs/`, `docs/`, `notebooks/`, `splits/`, `src/`, `tests/`). Everything written for people lives under `docs/`: `docs/requirements/` (the course guidelines PDF and the Phase 2 requirement text with a compliance checklist), `docs/proposal/` (the approved proposal), `docs/figures/` (every figure), `docs/tables/` (every CSV), `docs/submissions/phase2/` (the files handed in on Google Classroom), plus the three living documents `data_report.md`, `decision_log.md`, `setup_guide.md`. Notebooks write their figures and tables into `docs/`, not next to themselves.
- **Alternatives considered:** Leave the PDFs in the root and the statistics outputs in `notebooks/` (the state on 2026-10-09). Rejected: the root had two PDFs with spaces in their names and a one-off script (`verify_clinicdb.py`), and figures were split between `notebooks/` and `docs/figures/`, so a reader had to know who produced what.
- **Reason / evidence:** A reader (or grader) should find every document under `docs/` and every runnable thing under `src/`, `tests/` or `notebooks/`. Two code fixes were made in the same change: (1) `prepare_kvasir.py --raw` accepts both `data/raw/kvasir-seg` and its `Kvasir-SEG/` subfolder (the default had been changed on 2026-10-09 to the parent folder, which broke the documented layout; Member 3 hit it as challenge C2); (2) `verify_clinicdb.py` was removed because every check it printed is performed, and stopped on, by `prepare_clinicdb.py`.
- **Status:** implemented
- **Affects:** repository tree, `README.md`, `project-division/Project-Division-Phase-2.md` §4, `notebooks/02_dataset_statistics.ipynb`, `src/data/prepare_kvasir.py`

### DL-28 — `prepare_clinicdb.py` follows the same contract as `prepare_kvasir.py`
- **Date:** 2026-10-11   **Owner:** Member 1 (review of Member 2's script; outputs unchanged)
- **Decision:** The CVC-ClinicDB script takes `--raw`, `--out` and `--expected-images`, verifies every file (full decode, pairing, sizes, empty masks, at least one box) and stops before writing anything if a problem is found, and writes the same kind of `verification.json` as the Kvasir script (resolution range, unreadable/empty counts, boxes per image, specks ignored, mean and median polyp area). `tests/test_prepare_clinicdb.py` runs it end to end on a 4-image synthetic set.
- **Alternatives considered:** Leave the script with hard-coded paths and no test. Rejected: it could not be exercised by CI, and its report had fewer fields than the Kvasir one, so the two datasets were not documented to the same standard.
- **Reason / evidence:** The processed images, masks and labels are produced by exactly the same helper calls as before, so Member 2's numbers (612 images, 646 boxes, mean polyp area 9.1657%) are unchanged. 34 tests pass locally.
- **Status:** implemented
- **Affects:** `src/data/prepare_clinicdb.py`, `tests/test_prepare_clinicdb.py`, `docs/data_report.md` §2.5

### DL-29 — Phase 2 submission package
- **Date:** 2026-10-11   **Owner:** Member 1
- **Decision:** The Google Classroom submission is `F26-13.pdf` (the 2–4 page Phase 2 report required by the TA, sections: dataset source and description, data collection method, preprocessing steps, brief EDA, final dataset summary) and `F26-13.ipynb` (one Colab notebook that reproduces the whole Phase 2 pipeline: environment, tests, both datasets, statistics, corruption set, smoke test), plus the GitHub link. Both files live in `docs/submissions/phase2/` and are re-generated from the repository: the PDF from `report_source.html` with headless Chrome, the notebook assembled from the two member notebooks.
- **Alternatives considered:** (1) LaTeX for the PDF. Not available on the group's machines; the final Phase 6 report will be LaTeX, this short report does not need it. (2) Submitting `notebooks/03_environment_smoke_test.ipynb` as-is. Rejected: it does not contain the statistics step and installed unpinned package versions. (3) A `.py` driver script instead of a notebook. Rejected: the smoke test and the figures need Colab's GPU and are better shown with outputs.
- **Reason / evidence:** The TA's requirement text is kept verbatim in `docs/requirements/phase2_requirements.md` with a checklist that maps each requirement to the file that satisfies it.
- **Status:** implemented; the notebook was run on Colab ("Run all") and committed with all 16 code cells executed (2026-10-11)
- **Affects:** `docs/submissions/phase2/`, `docs/requirements/phase2_requirements.md`

## Part E — Phase 3: implementation and execution

### DL-30 — Phase 3 scope and division (one week)
- **Date:** 2026-10-11   **Owner:** Member 1
- **Decision:** Phase 3 (Monday–Sunday) delivers: the baseline trained on our split, the method (CASP v1), four control experiments, per-image results on Kvasir-SEG test and CVC-ClinicDB, a report and a reproducing Colab notebook. Member 1 owns the evaluation harness, configs, tables and report assembly (~25%); Member 2 the detector (~35%); Member 3 the segmenter and the method (~40%). Full plan: `project-division/Project-Division-Phase-3.md`.
- **Alternatives considered:** (1) Equal thirds. Rejected: Member 1 carried most of Phase 2 (repository, Kvasir pipeline, tests, CI, submission). (2) Everyone works on the method together. Rejected: in one week, parallel ownership of detector / segmenter / harness is the only way all runs finish.
- **Reason / evidence:** The TA's Phase 3 text is one line ("choose appropriate algorithms ... standard frameworks"); the detailed requirements arrive late (Phase 2's came 8 hours before the deadline), so the plan follows standard research practice for an implementation phase: fixed recipe, validation-only tuning, reproducible runs, per-image outputs.
- **Status:** accepted
- **Affects:** `project-division/Project-Division-Phase-3.md`

### DL-31 — Baseline recipe, fixed before training
- **Date:** 2026-10-11   **Owner:** Member 1 (Member 2 runs it)
- **Decision:** YOLOv8-m from COCO weights, 50 epochs, `imgsz=640`, batch 16, seed 42, `deterministic=True`, `patience=50` (no early stopping), Ultralytics default optimiser and augmentation, best checkpoint by val mAP50-95 (`configs/yolo_train.yaml`). SAM 2 `sam2_hiera_large.pt`, frozen, box prompt, `multimask_output=False`. Baseline inference: boxes with confidence ≥ 0.5 → SAM 2, union of masks per image, no detection = empty mask.
- **Alternatives considered:** (1) `imgsz=680` as the paper states. Not a multiple of 32; Ultralytics would round it to 704 silently, and the paper's own code uses 640. (2) A learning-rate / augmentation sweep. Rejected: one week; the comparison that matters is baseline vs method on the same detector. (3) YOLOv8-l (baseline README) or -s. Rejected: the paper says medium was chosen over both.
- **Reason / evidence:** Paper (arXiv 2409.09484): YOLOv8-m, input 680, batch 64, A100, SAM 2 large, 80/20 split, epochs and optimiser not stated; baseline README: 50 epochs; `Test.py`: `conf=0.5`, `imgsz=640`. Batch 16 is what a T4 holds.
- **Status:** done. Trained 2026-10-15 on Colab T4 (25 min, run by Member 1): val mAP50 0.953 / mAP50-95 0.750, test mAP50 0.943 / mAP50-95 0.747 (`docs/tables/phase3/yolo/summary.json`, curves `docs/figures/phase3_yolo_training_curves.png`, exact arguments `docs/tables/phase3/yolo/args.yaml`). Weights in Drive `MyDrive/F26-13/yolo/`, not in git.
- **Affects:** `configs/yolo_train.yaml`, `src/train_yolo.py`, `configs/experiments/baseline.yaml`

### DL-32 — Evaluation harness
- **Date:** 2026-10-11   **Owner:** Member 1
- **Decision:** `src/eval/metrics.py` reports per-image mean Dice and IoU with a percentile-bootstrap 95% CI (1,000 resamples, seed 42) and the dataset-pooled Dice and IoU (the paper's definition); an image with no prediction is an empty mask, Dice = IoU = 0 (DL-18), never skipped; multi-polyp images are scored as union of predicted masks vs the single GT mask; box precision / recall at IoU ≥ 0.5 by greedy matching of predicted boxes (confidence order) to mask-derived GT boxes. Every run writes `per_image.csv`, `detections.jsonl`, `summary.json`.
- **Alternatives considered:** (1) Per-image only. Rejected: not comparable with the paper. (2) Per-polyp matching of masks. Rejected: Kvasir-SEG ground truth is one mask per image, so polyp identity is not annotated. (3) No confidence intervals. Rejected: with 200 test images a 1–2 point Dice difference needs an interval to be read.
- **Reason / evidence:** DL-18 and DL-19 (Phase 2); 11 unit tests on synthetic masks.
- **Status:** implemented
- **Affects:** `src/eval/metrics.py`, `tests/test_metrics.py`, every `summary.json`

### DL-33 — Two-stage execution with a detection cache
- **Date:** 2026-10-11   **Owner:** Member 1 (Member 2 runs `detect.py`)
- **Decision:** YOLO runs once per dataset at confidence 0.05 and all candidate boxes are cached in `runs/detections/<dataset>.json`; every experiment reads the cache and applies its own thresholds. SAM 2 is wrapped so the image embedding is computed once per image and each prompt costs only the prompt decoder (`src/pipeline/sam2_prompter.py`).
- **Alternatives considered:** Re-run YOLO inside every experiment. Rejected: slower, and two experiments could silently see different detector outputs (non-determinism, different image sizes).
- **Reason / evidence:** Six experiments and a 27-point validation grid in one week are only feasible if detection is paid once; the cache also guarantees that B, T and C compare the same boxes.
- **Status:** done. Caches built 2026-10-15/16 on Colab T4 for val / test / ClinicDB / the nine corrupted settings (`runs/detections/*.json`, backed up in Drive `MyDrive/F26-13/detections/`); 156 / 310 / 865 candidate boxes at confidence ≥ 0.05 on 100 / 200 / 612 images. SAM 2 runs at 0.7–0.8 s per image including all CASP prompts.
- **Affects:** `src/pipeline/detect.py`, `src/pipeline/sam2_prompter.py`, `src/pipeline/run_experiment.py`

### DL-34 — CASP v1: confidence-aware self-prompting
- **Date:** 2026-10-11   **Owner:** Member 1 (design), Member 3 (owner of the code and the thresholds)
- **Decision:** Per detection with YOLO confidence c: c ≥ t_high → box prompt unchanged; t_low ≤ c < t_high → four candidate prompts (box; box enlarged by 10% and by 20% per side; box + positive point at its centre), SAM 2's predicted IoU selects the best, one self-prompting iteration re-prompts with the tight box and centroid of the selected mask (kept if SAM's score does not drop), and the mask is accepted only if SAM's predicted IoU ≥ s_min and it fills ≥ 10% of its box; c < t_low → dropped. t_low, t_high, s_min are chosen on `kvasir_val` only over t_low ∈ {0.15, 0.25, 0.35}, t_high ∈ {0.6, 0.7, 0.8}, s_min ∈ {0.6, 0.7, 0.8} by per-image mean Dice; the chosen values are written here before any test run.
- **Alternatives considered:** (1) Fine-tune SAM with perturbed prompts (PP-SAM style). Rejected: changes the frozen-SAM setting of the baseline and needs training time we do not have. (2) Learn a box-refinement model (RoBox-SAM style). Rejected: same reasons; v1 must be training-free. (3) Gaussian-YOLO localisation uncertainty as the signal. Rejected: requires modifying the detector; YOLO's confidence is the signal named in the proposal. (4) Test-time-augmentation box ensembles. Deferred to Phase 4: doubles detection cost. (5) Several self-prompting iterations. One iteration in v1 (RoBox-SAM reports most of the gain in the first); `self_prompt_iters` is a parameter.
- **Reason / evidence:** PP-SAM (CVPRW 2024) and BREPS (2026) show SAM's accuracy falls sharply with loose or shifted boxes; RoBox-SAM (2024) recovers it by moving the box and adding points; our Phase 2 smoke test showed SAM 2 at Dice 0.96–0.97 when the box is right and 0 when the detector misses, so the box, not the segmenter, is the lever. SAM's predicted IoU is used as the quality signal because it is free and needs no training. 14 unit tests with a mocked SAM.
- **Chosen thresholds (validation grid, 2026-10-16, run by Member 1 on Colab T4, commit `2b9c761`; `docs/tables/phase3/casp_val_grid.csv`):** t_low = 0.25, t_high = 0.6, s_min = 0.6; val mean Dice = 0.8985 (IoU 0.8400, 0 missed images, 12 false-positive boxes) against the baseline's 0.8661 (4 missed, 5 false positives) on the same 100 images. Three observations from the grid, kept here for Phase 4: (1) t_low matters most: t_low = 0.15 is worse than 0.25 and 0.35 at every matching t_high / s_min (corrected 2026-10-19, see change log), and 0.25 vs 0.35 differ by ≤ 0.002 Dice; (2) the lowest t_high (fewest refined detections) wins at every t_low, so refinement of uncertain boxes is at best neutral on val; (3) s_min = 0.7 and 0.8 give identical results, each one missed image worse than 0.6, and the false-positive count never changes with s_min, so the acceptance rule rejects almost nothing (SAM 2's predicted IoU is high even for false positives). Both chosen t_high and s_min sit on the edge of the grid; v1 keeps the grid as planned, and a wider grid or a different acceptance signal is a Phase 4 question.
- **Status:** implemented; thresholds chosen on val, written into `configs/experiments/casp*.yaml` and `threshold_only.yaml`
- **Affects:** `src/pipeline/refine.py`, `tests/test_refine.py`, `configs/experiments/casp*.yaml`, `configs/experiments/threshold_only.yaml`

### DL-35 — Experiment set
- **Date:** 2026-10-11   **Owner:** Member 1
- **Decision:** Six runs per test dataset, one config each: **B** baseline (conf 0.5); **T** threshold-only (t_low, no refinement, no acceptance); **C** CASP; **C-all** CASP without gating (every kept detection refined); **C-noiter** CASP without the self-prompting iteration; **O** oracle (ground-truth boxes → SAM 2). Datasets: `kvasir_test` and `clinicdb` for all six; `kvasir_val` for the grid only; the nine corrupted settings for B and C if time remains, otherwise first thing in Phase 4.
- **Alternatives considered:** More ablations (each candidate prompt alone, several s_min values on test). Rejected: the test split is touched once per experiment; extra variants go on the validation split in Phase 4.
- **Reason / evidence:** T isolates recall; C-all isolates gating; C-noiter isolates self-prompting; O bounds what any prompt refinement can achieve.
- **Status:** done. All six runs on `kvasir_test` and `clinicdb`, and B + C on all nine corrupted settings, run 2026-10-16 on Colab T4 by Member 1 (commit `2b9c761`); 30 result rows in `docs/tables/phase3/results.csv`; per-image files under `runs/` (git-ignored) and Drive `MyDrive/F26-13/runs_phase3/`. Outcome and consequences: DL-38.
- **Affects:** `configs/experiments/`, `docs/phase3_report.md` §5

### DL-36 — Phase 3 code layout and outputs
- **Date:** 2026-10-11   **Owner:** Member 1
- **Decision:** `src/eval/` (metrics, summarize), `src/pipeline/` (detect, sam2_prompter, refine, run_experiment), `src/train_yolo.py`, `configs/experiments/`, `configs/yolo_train.yaml`, `notebooks/04_phase3_colab.ipynb`, `docs/phase3_report.md`, `docs/tables/phase3/`. All run outputs go to the git-ignored `runs/` (and to Drive `MyDrive/F26-13/`); only `docs/tables/phase3/results.{csv,md}`, small figures and the report are committed. Tables are rebuilt by `summarize.py`, never typed.
- **Alternatives considered:** Notebooks as the primary code. Rejected: not testable in CI, not diffable; the notebook only calls the scripts.
- **Reason / evidence:** Same pattern as Phase 2 (DL-22, DL-27); 31 new tests run without a GPU.
- **Status:** implemented
- **Affects:** repository tree, `.github/workflows/ci.yml` (unchanged: `unittest discover` picks the new tests up), `requirements.txt` (+ PyYAML for the configs)

### DL-37 — What the one-week limit cut, and why
- **Date:** 2026-10-11   **Owner:** Member 1
- **Decision:** Cut from Phase 3 and moved to Phase 4 or later: a second training seed (variance of the baseline); the corrupted-set evaluation unless time remains on Saturday; TTA box ensembles; error analysis and the bias check (Phase 4 by the guidelines); any SAM fine-tuning (never, by DL-31).
- **Alternatives considered:** Run everything and accept untested code. Rejected: a wrong number in a results table is worse than a missing one.
- **Reason / evidence:** One week, one T4 per person, three people.
- **Status:** accepted
- **Affects:** `project-division/Project-Division-Phase-3.md` §1

### DL-38 — Phase 3 outcome: what the numbers change for Phase 4
- **Date:** 2026-10-17   **Owner:** Member 1 (all three to act on it)
- **Decision:** The Phase 3 result is reported as it is: CASP v1 improves per-image Dice over the baseline by +0.061 on Kvasir-SEG test and +0.080 on CVC-ClinicDB (paired bootstrap CIs exclude zero) and by +0.02 to +0.08 on every corrupted setting, **and** the ablation shows that the whole gain comes from the confidence gate letting detections between 0.25 and 0.5 through (run T equals run C). The prompt-refinement step, the self-prompting iteration and the acceptance rule are neutral in v1: SAM 2's predicted IoU was ≥ 0.78 for every uncertain detection, true or false, so `s_min` = 0.6 never rejected anything and the four-candidate selection changed Dice by < 0.01 on the images it touched. Phase 4 therefore (1) keeps the gate and the cached-detection design, (2) replaces the acceptance signal (candidates: YOLO confidence × SAM score, agreement between the four candidate masks, mask-area / box-fill consistency), chosen on `kvasir_val` by box precision at fixed recall, (3) widens the grid downwards for `t_high` and `s_min`, which both sat on the edge of the Phase 3 grid, and (4) reports box precision next to Dice in every table because the recall gain cost 23 (Kvasir) and 59 (ClinicDB) extra false-positive boxes.
- **Alternatives considered:** (1) Present C as the method and omit T. Rejected: T is the honest explanation of the gain and the division file's own rule ("T isolates recall"). (2) Re-tune `s_min` on the test results. Rejected: the test split is touched once (DL-35, rules in the division file). (3) Drop the refinement step now. Rejected for Phase 3: the step is cheap (2.4 prompts per image), harmless, and the Phase 4 filter needs the candidate masks it produces.
- **Reason / evidence:** `docs/phase3_report.md` §4–5: paired C − T = −0.002 on both test sets; `n_rejected` = 0 in every `per_image.csv`; minimum SAM score among uncertain detections 0.784 (Kvasir) / 0.791 (ClinicDB); oracle 0.952 / 0.945 shows the remaining gap is the detector; `docs/figures/phase3_examples_kvasir_test.png` shows the five worst CASP cases are all admitted false-positive boxes.
- **Status:** deferred (2026-10-24): not implemented in Phase 4, because Members 2 and 3 are available only on 31 October evening and 1 November and Phase 4's mandatory scope is evaluation and the bias check (DL-39). A CPU-only check of a confidence × SAM-score acceptance rule from the existing `detections.jsonl` logs (no SAM 2 re-run needed; ground-truth boxes from the labels and the oracle logs) is noted as Phase 5 analysis material, if time allows. The candidate-mask-agreement signal needs SAM 2 and stays open.
- **Affects:** `src/pipeline/refine.py` (acceptance signal), `configs/experiments/`, `docs/phase3_report.md` §7

## Part F — Phase 4: evaluation and bias check

### DL-39 — Phase 4 scope, division and workspace
- **Date:** 2026-10-24   **Owner:** Member 1
- **Decision:** Phase 4 (26 October – 1 November 2026; TA text: "Evaluate using relevant metrics (Accuracy, F1, RMSE, etc.) and perform a bias check") delivers: the TA's metrics for every Phase 3 run, a comparative table per dataset with paired bootstrap CIs, a bias check by subgroup (DL-40), an error analysis with a fixed failure taxonomy, the CVC-ClinicDB example figure, a report and a CPU-only notebook that rebuilds every table and figure from the per-image files. Member 1 does planning, decision log, pull-request review and the final rebuild check only (~15%, no code, no GPU session); Member 2 owns metrics, the bias check and the ClinicDB figure (~40%); Member 3 owns the comparison, the error analysis and the submission package (~45%). The DL-38 method work and a second seed are optional, start only after the mandatory items, and run on Kaggle (`notebooks/05_kaggle_driver.ipynb`). Colab remains the workspace; the project is not moved. No Phase 3 number is re-run or changed. Full plan: `project-division/Project-Division-Phase-4.md`.
- **Alternatives considered:** (1) Equal thirds again. Rejected: Member 1 ran every Colab session of Phase 3 (Phase 3 division §7), so Phase 4 is the phase where Members 2 and 3 do the hands-on work. (2) Move the whole project to Kaggle. Rejected: every mandatory Phase 4 step reads 30 `per_image.csv` files (about 2,000 rows), detection logs and saved masks and runs in minutes on CPU; Phases 5 and 6 are documentation only; Kaggle's advantage (unattended execution, C8) matters only for the optional 1–3 hour GPU jobs, which is what the Kaggle driver is for. (3) Put the DL-38 filter work in the mandatory list. Rejected: the TA's Phase 4 text asks for evaluation and a bias check, not a new method; the filter is a research follow-up that must not endanger the deliverable.
- **Reason / evidence:** Inputs already exist: `runs/*/*/per_image.csv` (columns `gt_area_percent`, `n_gt_polyps`, `n_candidates`, `max_confidence`, `dice`, `iou`, `pred_area_percent`, `pred_empty`, `box_tp/fp/fn`), `detections.jsonl` per run, masks for B and C, and per-image brightness / contrast / resolution in `docs/tables/dataset_statistics.csv` from Phase 2 (DL-25). Backup of all of it in Drive `MyDrive/F26-13/runs_phase3/`.
- **Status:** accepted
- **Affects:** `project-division/Project-Division-Phase-4.md`, `src/eval/`, `docs/phase4_report.md`, `docs/submissions/phase4/`

### DL-40 — Phase 4 metrics and bias-check design
- **Date:** 2026-10-24   **Owner:** Member 1 (Member 2 implements, Member 3 uses in the comparison)
- **Decision:** *Metrics.* Per image: Dice (= pixel F1, stated once), IoU, pixel precision, pixel recall, pixel accuracy, and mask-area error in percentage points of the image (|pred area % − GT area %|) in place of RMSE. Per dataset: the per-image means with 95% bootstrap CIs, the pooled Dice / IoU (DL-19), and detection precision, recall and F1 of boxes at IoU ≥ 0.5 (DL-32). Pixel accuracy is reported because the TA names it, with the note that polyps cover about 9–15% of an image so an empty prediction already scores about 0.9. *Bias check.* A factor is a per-image attribute known without the model's output; for each factor the images are split into subgroups (terciles for continuous factors, computed per dataset so each tercile has equal n) and the table shows n, Dice for B / T / C, miss rate, false-positive boxes per image, and the paired C − B gap with a 95% CI. Factors: polyp size (`gt_area_percent`), brightness, contrast, image resolution (width × height), single vs multiple polyps, dataset, corruption type and severity. A result counts as a bias finding only when the CI of the subgroup difference excludes zero; otherwise it is reported as "no evidence". The report also names the pipeline's own sources of bias (detector trained on Kvasir-SEG only; thresholds tuned on 100 clean Kvasir-SEG validation images; two hospitals, different cameras and polyp sizes) and what would remove them. *Error taxonomy.* One label per image and run, in this order: missed (empty prediction, GT present), false positive (prediction with zero GT overlap), extra box (Dice ≥ 0.7 and `box_fp` ≥ 1), under-segmentation (Dice < 0.7, pred area < GT area), over-segmentation (Dice < 0.7, pred area ≥ GT area), good (Dice ≥ 0.7, `box_fp` = 0). The 0.7 boundary follows the Phase 3 report's "acceptable mask" line and is recorded here so it is not tuned later.
- **Alternatives considered:** (1) Report RMSE on mask pixels. Rejected: for binary masks RMSE is √(1 − accuracy), so it adds no information; the area error says something a clinician can read. (2) Subgroups by fixed thresholds (e.g. polyp area < 5%) instead of terciles. Rejected for the main tables because ClinicDB polyps are smaller, so fixed cuts give subgroups of very unequal n; fixed cuts may be added as a secondary view. (3) Demographic or patient-level bias. Not possible: neither dataset ships patient attributes; the report says so explicitly. (4) A learned failure classifier. Rejected: a six-rule taxonomy is transparent, reproducible and enough for 1,624 image-run pairs.
- **Reason / evidence:** TA text names Accuracy, F1 and RMSE; `docs/phase3_report.md` §5 already shows Dice by polyp-size tercile and §7 lists the error analysis as the next step; Phase 2 statistics (`docs/tables/dataset_statistics.csv`, DL-25) give brightness, contrast and resolution per image, so no new measurement is needed; class imbalance: mean polyp area 9.2% (ClinicDB) and about 15% (Kvasir-SEG) in `docs/tables/dataset_comparison.csv`.
- **Status:** accepted (implementation by Members 2 and 3 in Phase 4)
- **Affects:** `src/eval/metrics.py`, `src/eval/bias_check.py`, `src/eval/error_analysis.py`, `docs/tables/phase4/`, `docs/phase4_report.md`

### DL-41 — Phase 4 comparison and error-analysis rules
- **Date:** 2026-11-08   **Owner:** Member 3
- **Decision:** (1) *Pixel metrics from saved columns.* Per image, overlap = Dice × (pred area % + GT area %) / 2; pixel precision = overlap / pred area (0 for an empty prediction, so a missed polyp also counts in precision, as in DL-18); pixel recall = overlap / GT area; pixel accuracy = 1 − (pred + GT − 2·overlap) / 100; area error = |pred − GT| in percentage points. No masks or re-runs needed. (2) *Phase 3 values kept.* Dice, IoU, their CIs and the pooled scores in the Phase 4 tables are read from `docs/tables/phase3/results.csv`, so no Phase 3 number moves. Per-run CIs of the new metrics use `metrics.bootstrap_ci` with its defaults (1,000 resamples, seed 42), the same as Phase 3. (3) *Paired comparisons.* Every run is compared with B and with T on the same images (seed 42, 2,000 resamples); an image counts as better or worse when the metric changes by more than 0.0001 (area error: lower is better). (4) *Failure taxonomy*, one label per image, first match wins: missed (no prediction) → false positive (Dice = 0) → extra box (≥ 1 correct and ≥ 1 false box at IoU ≥ 0.5) → good (Dice ≥ 0.7) → under-segmentation (pred area < GT area) → over-segmentation. A Dice ≥ 0.7 image whose only box fails the IoU ≥ 0.5 match (e.g. an enlarged prompt box) counts as good, not as a false box.
- **Alternatives considered:** (1) Recompute pixel metrics from the saved masks. Rejected: masks exist only for B and C on Kvasir-SEG test; the area columns give the same numbers for every run. (2) Leave pixel precision undefined for empty predictions. Rejected: means would silently drop the worst images, the problem DL-18 fixed for Dice. (3) Extra box only when Dice < 0.7. Rejected: a false alarm next to a good mask is still a false alarm, and it is the main new error of C.
- **Reason / evidence:** All 30 run summaries reproduce `results.csv` exactly (Dice, misses, box precision and recall); paired C − B = +0.061 / +0.080 as in the Phase 3 report; 27 / 8 Kvasir wins and losses as in Phase 3. Unit tests: `tests/test_compare.py`, `tests/test_error_analysis.py`.
- **Status:** accepted
- **Affects:** `src/eval/compare.py`, `src/eval/error_analysis.py`, `docs/tables/phase4/`, `docs/phase4_report.md` §1, §3

### DL-42 — Phase 4 metrics and subgroup analysis implementation
- **Date:** 2026-11-10   **Owner:** Member 2
- **Decision:** Implement the Phase 4 evaluation metrics and bias-analysis tables using the existing Phase 3 per-image results and Phase 2 dataset statistics. Per-image metrics include Dice, IoU, pixel precision, pixel recall, pixel accuracy and absolute mask-area error in percentage points. Dataset summaries include per-image means, 95% percentile-bootstrap confidence intervals, pooled Dice/IoU, and detection precision, recall and F1. The bias analysis produces separate subgroup tables for polyp size, brightness, contrast, image width, image height, polyp count, dataset and corruption. Continuous factors use low, medium and high tertiles. Reference cutoffs are calculated from baseline results within each dataset and reused for the corresponding runs. The C − B comparison uses matching image IDs and reports a 95% bootstrap confidence interval.
- **Alternatives considered:** (1) Re-run Phase 3 experiments to obtain new results. Rejected because Phase 4 evaluates existing results without changing the original experiments. (2) Use fixed thresholds for continuous factors. Rejected for the main analysis because the distributions differ between datasets. (3) Compare unpaired subgroup averages. Rejected because matching the same images provides a more appropriate comparison of C against B. (4) Use pixel accuracy or RMSE as the main segmentation measure. Rejected as explained in DL-40. The pixel-metric definitions are the same as DL-41 (an empty prediction has pixel precision 0).
- **Reason / evidence:** The implementation reads existing per-image CSV files and `docs/tables/dataset_statistics.csv`. Subgroup C − B intervals use 2,000 paired bootstrap resamples (`N_BOOTSTRAP` in `bias_check.py`), a 95% confidence level and random seed 42; the per-run Dice and IoU intervals stay the Phase 3 ones (1,000 resamples, DL-32). The generated tables are saved under `docs/tables/phase4/`, with corresponding subgroup figures under `docs/figures/`. The implementation was checked with 18 passing unit tests: 13 metrics tests and 5 bias-analysis tests. Threshold-only values are absent for corrupted groups where no corresponding T runs exist; these values are left missing rather than estimated.
- **Status:** implemented
- **Affects:** `src/eval/metrics.py`, `src/eval/bias_check.py`, `tests/test_metrics.py`, `tests/test_bias_check.py`, `docs/tables/phase4/`, `docs/figures/phase4_bias_*.png`, `docs/phase4_report.md`

### DL-43 — ClinicDB best and worst segmentation examples
- **Date:** 2026-11-10   **Owner:** Member 2
- **Decision:** Create a qualitative comparison figure containing the five best and five worst CASP segmentation examples from the CVC-ClinicDB test set. Each example displays the original image, ground-truth mask, baseline prediction and CASP prediction, alongside baseline and CASP Dice scores.
- **Selection method:** Select the five lowest CASP Dice scores for the worst examples and the five highest for the best examples. Sort by CASP Dice, using image ID as a deterministic tie-breaker.
- **Reason / evidence:** This provides a visual comparison of CASP performance across strong and weak cases using the existing Phase 3 predictions. The script checks that all four images/masks exist and have matching dimensions before generating the figure.
- **Output:** `docs/figures/phase4_examples_clinicdb.png` (10 rows × 4 columns).
- **Status:** implemented
- **Affects:** `src/eval/clinicdb_examples.py`, `docs/figures/phase4_examples_clinicdb.png`

### DL-44 — Fallback Rule F: context-based suppression of uncertain boxes
- **Date:** 2026-11-12   **Owner:** Member 1 (with Member 3)
- **Decision:** In Phase 5, evaluate an image-level fallback selection rule ($F$): if an image contains at least one YOLO detection with confidence $\ge 0.50$, output the baseline ($B$) prediction (discarding all candidate boxes below 0.50); if no detection reaches 0.50, output the threshold-only ($T$, or CASP $C$) prediction ($F_T$ and $F_C$). The rule uses fixed thresholds 0.25 and 0.50 determined in Phase 3, without tuning on the test splits.
- **Alternatives considered:**
  1. Box-level filtering using SAM 2's predicted IoU score ($s_{\min}$). Rejected: as proven in DL-45, SAM 2's score measures prompt-to-mask boundary compliance rather than semantic class and has an AUROC of 0.47–0.53 in the 0.25–0.50 confidence band.
  2. Training an auxiliary binary classifier on candidate box features. Rejected: requires retraining or held-out training data that would risk overfitting the small validation split.
  3. Image-level aggregation by bounding-box count threshold. Rejected: polyp count varies across patients, but clinical endoscopy statistics confirm that >95% of colonoscopy frames contain at most one polyp (194/200 Kvasir-SEG and 582/612 ClinicDB).
- **Reason / evidence:** Bayes' rule dictates that an uncertain box ($0.25 \le c < 0.50$) is far less likely to be a genuine polyp when a confident polyp ($\ge 0.50$) has already been detected. In our saved logs, the probability that an uncertain box is a true polyp is only 7% (1 of 14) on Kvasir-SEG and 27% (11 of 41) on ClinicDB when a confident box is present, compared to 64% (16 of 25) and 66% (50 of 76) when no confident box exists. Evaluating $F_C$ cuts extra-box images from 58 to 29 on ClinicDB while maintaining identical mean Dice (0.756 vs 0.757) and preserving recall.
- **Status:** implemented
- **Affects:** `src/eval/filter_analysis.py`, `docs/tables/phase5/`, `docs/phase5_report.md` §1, §3

### DL-45 — Box-level ground-truth labelling and AUROC discrimination analysis
- **Date:** 2026-11-13   **Owner:** Member 1 (with Member 3)
- **Decision:** Evaluate whether candidate prompt signals can distinguish true polyp detections from false-positive detections at the individual box level without running GPU inference. Every candidate box proposed by YOLO at threshold 0.25 is matched against the ground-truth boxes from the oracle ($O$) run, greedily in order of confidence at IoU $\ge 0.5$ (the same rule as `metrics.match_boxes` in the evaluation). Calculate the Area Under the Receiver Operating Characteristic curve (AUROC) with 95% bootstrap confidence intervals (2,000 resamples, seed 42) for: (1) YOLO confidence, (2) SAM 2 predicted IoU score, (3) confidence × SAM score product, and (4) image context (binary indicator: absence of any box $\ge 0.50$ in the same image).
- **Alternatives considered:**
  1. Evaluate only image-level Dice and IoU metrics. Rejected: image-level averages aggregate mask overlap and conceal whether individual false alarms are being rejected or accepted.
  2. Re-run mask generation with alternative candidate-prompt selection heuristics. Rejected: Phase 3 ablations already showed candidate selection was neutral; box-level AUROC directly diagnoses why.
- **Reason / evidence:** Over all kept boxes, YOLO confidence achieves AUROC 0.861 (Kvasir) and 0.820 (ClinicDB), while SAM 2 score achieves 0.685 and 0.656 only due to correlation with YOLO confidence ($r = 0.36, 0.44$). Within the critical uncertain band ($0.25 \le c < 0.50$), SAM 2's score yields AUROC 0.527 [0.340, 0.708] on Kvasir and 0.469 [0.366, 0.580] on ClinicDB—pure chance. In contrast, image context achieves AUROC 0.766 [0.647, 0.875] and 0.678 [0.594, 0.762], confirming that contextual suppression is the only viable heuristic for filtering false positives without semantic retraining.
- **Status:** implemented
- **Affects:** `src/eval/filter_analysis.py`, `tests/test_filter_analysis.py`, `docs/tables/phase5/box_signals.csv`, `docs/tables/phase5/signal_auroc.csv`, `docs/figures/phase5_box_signals.png`, `docs/phase5_report.md` §3.2–3.3

### DL-46 — Hosted interactive Gradio demonstration and deployment architecture
- **Date:** 2026-11-14   **Owner:** Member 1 (with Member 2)
- **Decision:** Build a lightweight web application using Gradio (`app/app.py`) to demonstrate the comparative inference of Baseline ($B$), Threshold-only ($T$), CASP ($C$), and Fallback ($F_C$) side-by-side on uploaded colonoscopy images. The demo reuses `src/pipeline/refine.py` and `src/pipeline/sam2_prompter.py` without code modification, running YOLOv8 once at $conf = 0.05$ to populate candidate boxes and displaying resulting segmentation overlays and agreement metrics. The app is targeted for deployment on Hugging Face Spaces (CPU Basic tier).
- **Alternatives considered:**
  1. Deploying a full GPU instance with live model fine-tuning. Rejected: unnecessary and incurs commercial hosting costs for a university demonstration.
  2. Pre-computing static HTML gallery of test set predictions. Rejected: course guidelines explicitly reward an interactive hosted demonstration where users can upload novel frames.
  3. Packaging YOLO and SAM 2 model weights directly into the Git repository. Rejected: violates repository size rules and DL-12. Large weights are provided via environment variables (`YOLO_WEIGHTS`, `SAM2_CHECKPOINT`) or Space storage.
- **Reason / evidence:** Unit tests for demo logic (`tests/test_app_logic.py`) verify the fallback rule and variant mask construction using mocked SAM 2 prompters without requiring PyTorch/CUDA. Standalone execution is containerized via `app/requirements.txt` and `app/deploy_space.bat`.
- **Status:** implemented
- **Affects:** `app/`, `tests/test_app_logic.py`, `docs/figures/phase5_clinicdb_demo.png`, `docs/figures/phase5_kvasir_demo.png`, `docs/phase5_report.md` §4

### DL-47 — Detector retraining with seed 43 for multi-seed validation
- **Date:** 2026-11-15   **Owner:** Member 1 (with Member 3)
- **Decision:** Retrain YOLOv8-m on Kvasir-SEG train split from scratch using a second random seed (seed 43, DL-31 training recipe) and repeat runs $B$, $T$, $C$, and $F_T$ on both clean test sets. Results are saved in separate directories (`runs_phase5_s43/`) without modifying any Phase 3 or Phase 4 outputs. Evaluate whether the confidence gate gain ($C - B$) and Fallback Rule $F$ replicate independently of detector initialization randomness.
- **Alternatives considered:**
  1. Rely solely on seed 42 results. Rejected: Fallback Rule F was conceived after inspecting seed 42 error distributions; evaluating an independently trained detector ensures rule F is not overfitted to specific seed 42 box artifacts (open item O6).
  2. Retraining on 5–10 random seeds. Rejected: university compute budget and Colab GPU session constraints make multi-run training expensive, while 2 seeds are sufficient to verify that the theoretical insights hold across distinct weight initializations.
- **Reason / evidence:** Training YOLOv8-m with seed 43 yields test mAP50 0.924 (vs 0.943 for seed 42) and recall 0.855 (vs 0.908). On seed 43, the confidence gate gain replicates on both datasets: $C - B = +0.028$ [+0.004, +0.057] on Kvasir-SEG and $+0.070$ [+0.052, +0.089] on ClinicDB. Fallback rule $F_T$ replicates its benefits: Dice matches $T$ (0.890 vs 0.885 on Kvasir; 0.782 vs 0.783 on ClinicDB), extra-box images decrease from 25 to 19 (Kvasir) and from 56 to 24 (ClinicDB), and box F1 improves. SAM 2 score AUROC in the uncertain band replicates as random noise (0.398 and 0.422).
- **Status:** implemented
- **Affects:** `notebooks/08_phase5_seed43_colab.ipynb`, `src/eval/seed_compare.py`, `tests/test_seed_compare.py`, `docs/tables/phase5/seed_comparison.*`, `docs/phase5_report.md` §3.4

## Part G — Phase 6: final report and submission

### DL-48 — Final report, model release and submission package
- **Date:** 2026-11-29   **Owner:** Member 3 (report source and CI: Member 1)
- **Decision:** The final report is one IEEE two-column LaTeX paper in `docs/final_report/` (one `.tex` file per section, built by GitHub Actions), covering the whole project rather than repeating the phase reports. Following the TA's Phase 6 text it has two sections beyond the guideline items: *Implementation and Workflow* (every step with its script or notebook) and *Running the Code and Reproducing the Results*. Every number is taken from the committed tables; no experiment is re-run. The two trained detectors are published as files of the GitHub release `v1.0` (`yolov8m_kvasir_s42_best.pt`, `yolov8m_kvasir_s43_best.pt`) and linked from the README and the report; SAM 2 is linked to its official checkpoint. The submission package is `docs/submissions/phase6/` (`F26-13.pdf` and `F26-13_latex_source.zip`), with the checklist in `docs/requirements/phase6_requirements.md`.
- **Alternatives considered:** (1) Commit the weights to the repository. Rejected: DL-12 keeps checkpoints out of git, and release files give the same download link without growing the history. (2) Host the weights on Google Drive. Rejected: the links depend on one member's account; a release stays with the repository. (3) A video demonstration. Not required for this phase (TA); the hosted demo (DL-46) shows the system working.
- **Reason / evidence:** TA Phase 6 submission text; guidelines §2.1 and §3.6. The report builds without errors or overfull lines (14 pages).
- **Status:** implemented
- **Affects:** `docs/final_report/`, `README.md`, `requirements.txt` (PyYAML range so the package installs on Python 3.14 as well), `docs/submissions/phase6/`, `docs/requirements/phase6_requirements.md`, `project-division/Project-Division-Phase-6.md`

## Change log

Dated record of what changed and why. One line per change; the `DL-` number links it to the decision.

| Date | Change | Why / decision |
|---|---|---|
| 2026-10-06 | `project-division/Project-Division-Phase-2.md` created: task division, baseline facts, decisions D1–D5. | Phase 2 kickoff. |
| 2026-10-06 | PDFs moved to the repository root (commit `295172a`). | DL-12 |
| 2026-10-07 | `.gitignore` and `requirements.txt` created; division file updated (task 1.3 outputs a report, PDFs in root, `.venv/` ignored). | DL-10, DL-12 |
| 2026-10-07 | `.gitignore` patterns anchored to the root after `data/` was found to ignore `src/data/`. | DL-12 |
| 2026-10-07 | Kvasir-SEG downloaded (46,227,172 bytes, SHA-256 verified) into `data/raw/kvasir-seg/`. | DL-14 |
| 2026-10-07 | `.venv/` created on D: with numpy 2.5.3, Pillow 12.3.0, opencv-python-headless 5.0.0.93. | DL-13 |
| 2026-10-07 | `src/data/common.py` and `src/data/prepare_kvasir.py` added. | DL-04 to DL-08 |
| 2026-10-07 | `verify_raw()` changed to fully decode every file and check empty masks before writing output; counts added to `verification.json`. | DL-11 |
| 2026-10-07 | Read-only verification run passed (1,000 / 1,000 / 1,000; 0 unreadable; 0 empty). | DL-11 |
| 2026-10-07 | Full `prepare_kvasir.py` run: split files, 1,000 image copies, 1,000 PNG masks, 1,000 labels, 2 reports. Independent check of every output passed. | DL-01, DL-02, DL-04 to DL-09 |
| 2026-10-07 | `configs/kvasir.yaml` written; package versions pinned in `requirements.txt`. | DL-13, DL-15 |
| 2026-10-07 | `docs/data_report.md` created with the Kvasir-SEG section. | — |
| 2026-10-07 | `common.py` docstring corrected: the official box file agrees with our convention to within 1 px per side, not exactly. | DL-07 |
| 2026-10-08 | Member 1 committed the ten Phase 2 files on `project-divison` (one file per commit, `e546895`..`339130a`). | DL-21 |
| 2026-10-08 | Split D1 accepted by Member 1. | DL-02 |
| 2026-10-08 | This decision log created; division file updated (machine facts, decision status, link to this log). | DL-21 |
| 2026-10-08 | Git housekeeping: 1,157 orphaned blobs (157 MB) and 12 half-written objects (239 MB) left in `.git/` by the 2026-10-06 attempt to stage `.venv/` were removed with `git prune` and `git gc`; `.git/` went from 399 MB to 2 MB; `git fsck` clean before and after; no commit changed. | DL-12 |
| 2026-10-08 | `prepare_kvasir.py`: `--expected-images` option added (default 1000) so the script can run on synthetic data in tests. | DL-22 |
| 2026-10-08 | `tests/` added (25 tests) and `.github/workflows/ci.yml` created. | DL-22 |
| 2026-10-08 | `README.md` rewritten. | DL-23 |
| 2026-10-09 | CVC-ClinicDB preprocessing and verification completed (612 images, masks and labels). | DL-03, DL-24 |
| 2026-10-09 | Dataset statistics notebook, per-image statistics, comparison table and plots added; cross-dataset findings documented. | DL-25 |
| 2026-10-09 | `src/data/make_corruptions.py` added: blur, brightness/contrast and Gaussian noise at 3 strengths on the 200 Kvasir-SEG test images (9 settings, PNG output, noise seeded per image). | DL-20 |
| 2026-10-09 | DL-21 revised: each member works on their own branch from `main` and merges by pull request; `project-divison` no longer used for new work. | DL-21 |
| 2026-10-09 | `notebooks/03_environment_smoke_test.ipynb` added: Colab environment, baseline checks, both datasets prepared, YOLO → SAM 2 smoke test on 5 test images (pipeline runs; 1 of 5 polyps missed by YOLO), corruption set built, overlay check 20/20 on both datasets. | DL-15, DL-17, DL-18, DL-20, DL-26 |
| 2026-10-09 | `docs/setup_guide.md` and four figures in `docs/figures/` added; `requirements-colab.txt` added and `requirements.txt` comment updated. | DL-26 |
| 2026-10-09 | `tests/test_make_corruptions.py` added (4 tests); DL-20 parameters recorded and status set to implemented. | DL-20, DL-22 |
| 2026-10-11 | Repository reorganised: PDFs moved to `docs/requirements/` and `docs/proposal/`, statistics figures to `docs/figures/stats_*.png`, CSVs to `docs/tables/`, `verify_clinicdb.py` removed; `docs/requirements/phase2_requirements.md` added with the TA's text and a compliance checklist. | DL-27 |
| 2026-10-11 | `prepare_kvasir.py`: `--raw` accepts both `data/raw/kvasir-seg` and `data/raw/kvasir-seg/Kvasir-SEG` (fixes challenge C2); test added. | DL-27 |
| 2026-10-11 | `prepare_clinicdb.py` rewritten with `--raw/--out/--expected-images`, verify-before-write and a fuller report; `tests/test_prepare_clinicdb.py` added (4 tests). Outputs unchanged. | DL-28 |
| 2026-10-11 | `notebooks/02_dataset_statistics.ipynb` writes to `docs/figures/` and `docs/tables/`; `notebooks/03_environment_smoke_test.ipynb` installs the pinned versions from `requirements-colab.txt`. Both need a re-run on Colab to refresh the outputs of the edited cells. | DL-26, DL-27 |
| 2026-10-11 | `docs/data_report.md`: CVC-ClinicDB citation corrected (Bernal et al., CMIG 2015), usage terms quoted from the grand-challenge page, metric definitions added, sections 4–6 (corruption set, validation, final summary) added. | DL-24, DL-25 |
| 2026-10-11 | `docs/submissions/phase2/`: `F26-13.pdf`, `report_source.html`, `F26-13.ipynb` created. `README.md` and division-file tree updated. | DL-29 |
| 2026-10-11 | `F26-13.ipynb`: install cell no longer installs `requirements.txt` (Pillow upgrade broke the Colab kernel, challenge C7); clone cells in both Colab notebooks made safe to re-run. | DL-26, DL-29 |
| 2026-10-11 | `F26-13.ipynb` executed on Colab (T4, commit `343fa1a`): all 16 cells ran without error, 34 tests OK, same verification numbers as the local runs. Executed notebook committed; `docs/figures/` (9 PNG) and `docs/tables/` (2 CSV) regenerated by that run; Kvasir brightness/contrast updated to 97.477 / 59.408 in the data report. | DL-25, DL-29 |
| 2026-10-11 | Phase 3 planned and scaffolded on `kashish-phase3`: `project-division/Project-Division-Phase-3.md`, DL-30..37, `src/eval/{metrics,summarize}.py`, `src/pipeline/{refine,run_experiment,detect,sam2_prompter}.py`, `src/train_yolo.py`, `configs/yolo_train.yaml`, `configs/experiments/*.yaml`, `notebooks/04_phase3_colab.ipynb`, `docs/phase3_report.md` skeleton; 31 new tests (65 total). GPU parts untested until the first Colab run. | DL-30 to DL-37 |
| 2026-10-16 | `notebooks/04_phase3_colab.ipynb`: every experiment run (grid, baseline-on-val, sections 8–9) saved to Drive as it finishes and skipped on re-run (`run_saved`); detection caches restored from Drive; one progress line per run. Reason: a dropped Colab session silently lost two hours of grid runs (setup guide C8). Pipeline code, configs and metrics unchanged. | DL-33, DL-34, DL-35 |
| 2026-10-16 | CASP thresholds chosen on `kvasir_val` (27-run grid, Colab T4, commit `2b9c761`, run by Member 1): t_low 0.25, t_high 0.6, s_min 0.6, val Dice 0.8985 vs baseline 0.8661. Written into `configs/experiments/{casp,casp_all,casp_noiter,threshold_only}.yaml` and DL-34; `docs/tables/phase3/casp_val_grid.csv` committed from the Colab run. | DL-34 |
| 2026-10-17 | Phase 3 runs completed on Colab T4 by Member 1 (training 2026-10-15; caches, grid, six experiments on both test sets, B + C on nine corrupted settings 2026-10-16; commit `2b9c761`). Committed evidence: `docs/tables/phase3/results.{csv,md}` (30 rows; the local `summarize.py` rebuild is byte-identical to the Colab one), `casp_val_grid.csv`, `yolo/{summary.json,results.csv,args.yaml}`; figures `phase3_recall_vs_threshold.png`, `phase3_yolo_training_curves.png`, `phase3_corrupted_dice.png`, `phase3_examples_kvasir_test.png` (the last two built locally from `runs/`); executed `notebooks/04_phase3_colab.ipynb`. Per-image files and masks stay in `runs/` (git-ignored) and Drive `MyDrive/F26-13/runs_phase3/`. | DL-31, DL-33, DL-35 |
| 2026-10-17 | `docs/phase3_report.md` written from the tables (§0–7); DL-31/33/35 statuses closed; DL-38 added (outcome: the gain is recall, the acceptance rule is inert, what Phase 4 changes); execution record added to `project-division/Project-Division-Phase-3.md` §7; README status and headline numbers updated. | DL-38 |
| 2026-10-17 | Open items of Phase 3 logged with an owner and a due phase each (`project-division/Project-Division-Phase-3.md` §7, O1–O9; report §7 item 6): ClinicDB example figure, training console log, report sections by Members 2 and 3, submission package and requirements checklist, Kaggle driver, second seed, DL-38 method work, error/bias analysis, local PyYAML. Phase 3 results merged into `main` (PR #10, `28b44d3`). | DL-30, DL-38 |
| 2026-10-19 | `docs/phase3_report.md` §4 (Method, now split into 4.1–4.4) and the ablation reading in §5 rewritten by Member 3 in plain language; tables and numbers unchanged. Numbers re-checked against `docs/tables/phase3/results.csv` and `casp_val_grid.csv`; one grid statement corrected: `t_low` = 0.15 is worse than 0.25 and 0.35 at every matching `t_high` / `s_min`, but not worse than every 0.25/0.35 row (best 0.15 row 0.8860 > worst 0.35 row 0.8851); same correction made in DL-34. Two wording fixes in §4.2 (enlarged boxes are 10% / 20% per side) and §5 ablation 4 (refining confident boxes helped 16 Kvasir images, so not "can only hurt"). | DL-34, DL-38 |
| 2026-10-20 | `notebooks/05_kaggle_driver.ipynb` added (open item O5, Member 3): the Colab driver's data, detection-cache, experiment and table steps for Kaggle, so long runs continue with the browser closed. Reuses `best.pt` and detection caches from a Kaggle input dataset when present, otherwise trains / builds them; `SMOKE = True` runs 5 images per experiment. Setup guide C9 added; README §6 table lists the notebook; division file §7 updated for 3.6, O3 and O5. Pipeline code, configs and metrics unchanged. | DL-33, DL-35 |
| 2026-10-20 | `docs/phase3_report.md` §4.4, §5 re-checked against the per-image files in Drive `runs_phase3/` (`per_image.csv`, `detections.jsonl` of B, T, C, C-all, C-noiter, O): (1) the plain box won for 53% / 53% of uncertain detections, not 40% / 36% (the old figure left out the cases where self-prompting was then kept, so the three shares added up to 87%); (2) T − B on Kvasir is +0.0625 → +0.062, not +0.063; (3) the 17 rescued Kvasir images average Dice 0.75 with T and 0.73 with C. Every other number in §4–5 matched. Also measured: box precision/recall use the prompt box, which costs C one true-positive box on Kvasir (195 vs 196 for T) and three on ClinicDB (501 vs 504); Dice is unaffected. | DL-34, DL-38 |
| 2026-10-20 | `docs/phase3_report.md` §2 (Detector) and §3 (Baseline reproduction) rewritten by Member 2 in plain language; tables and numbers unchanged from the earlier draft. Added the training-recipe table in §2.1, the precision-versus-recall steps behind `t_low` = 0.25 in §2.3, and the pooled-versus-per-image explanation in §3.2. Division file §7 rows 2.5 and O3 updated. | DL-31, DL-33 |
| 2026-10-21 | Phase 3 submission package built in the Phase 2 format: `docs/submissions/phase3/report_source.html` → `F26-13.pdf` (title page with names and roll numbers + 4 pages, A4, headless Chromium, organised by the TA's six required headings, references in IEEE style), `F26-13.ipynb` (the executed `notebooks/04_phase3_colab.ipynb` with a title cell, names and roll numbers, a section-to-report map, and a new section 10 that shows the report's tables and figures, executed from the committed tables and the per-image files), `examples_short.png` (2 best + 2 worst rows of Figure 5.1). Every number in the main results table checked by script against `results.csv`. Also: broken characters (UTF-8 read as Windows-1252, e.g. `Â§` for §) repaired in `phase3_report.md` §2–3, this log and the division file; §5 Figure 5.1 text corrected (four of the five worst cases are an extra box, not five: worst #5 keeps one box). README and division file §7 point to the package; `docs/requirements/phase3_requirements.md` records the TA's Phase 3 text and where each item is met. Paired-difference CIs in report §5 recomputed with `metrics.bootstrap_ci` (seed 42, 2,000 resamples) so they can be reproduced from the notebook; means and win/loss counts unchanged, endpoints move by ≤ 0.005 (C − B on ClinicDB now [+0.060, +0.100]). Report §2.3 false-box counts corrected from 12 / 55 to 11 / about 53 (read from the markers of `docs/figures/phase3_recall_vs_threshold.png`; the notebook printed only the recall values, which are unchanged); §2–3 otherwise re-checked against `yolo/summary.json`, `args.yaml`, the detection caches, the per-image files and the paper (Table 1, §3.2). | DL-30, DL-38 |
| 2026-10-24 | Phase 4 planned on `kashish-phas4`: `project-division/Project-Division-Phase-4.md` (scope, Colab-stays-workspace decision, division with Member 1 on planning and review only, day plan, open items O1–O9 carried over), DL-39 and DL-40 added. No code, config or Phase 3 table changed. | DL-39, DL-40 |
| 2026-10-24 | Phase 4 plan sized for the real availability (Members 2 and 3: Friday 31 Oct evening + Sunday 1 Nov): optional tasks 2.5 and 3.6 (second seed, Kaggle run, DL-38 filter and grid) deferred; open items O5–O7 marked deferred; section 5 of `Project-Division-Phase-4.md` replaced by the Friday-and-Sunday schedule; DL-38 status set to deferred with the CPU-only confidence × SAM-score check noted for Phase 5. No code, config or table changed. | DL-38, DL-39 |
| 2026-11-08 | Phase 4, Member 3 (`zahra-phase4`): `src/eval/compare.py` (metrics for every run, 162 paired comparisons vs B and T), `src/eval/error_analysis.py` (failure taxonomy for 30 run/dataset pairs, worst-10 lists, the 75 ClinicDB images no run except O segments, Kvasir-SEG images where C wins or loses), 12 new tests, `notebooks/06_phase4_analysis.ipynb` (executed, CPU only), `docs/tables/phase4/`, figures `phase4_error_taxonomy.png`, `phase4_clinicdb_misses.png`, `phase4_c_vs_b.png`, and `docs/phase4_report.md` §1, §3, §5, §6 (§2 and §4 left for Member 2). `pandas==2.3.3` added to `requirements.txt` for CI. No Phase 3 run, config or table changed. Note: ClinicDB C box recall is 501/646 = 0.7755, so 0.776 in the Phase 4 tables; the Phase 3 tables show 0.775 because `results.csv` stores it rounded to four decimals first. | DL-40, DL-41 |
| 2026-11-10 | Phase 4, Member 2 (`khushbakht-phase4`): pixel precision, recall, accuracy, mask-area error and detection F1 added to `src/eval/metrics.py`; `src/eval/bias_check.py` builds eight subgroup tables and figures (dataset, polyp size, brightness, contrast, width, height, polyp count, corruption) from the Phase 3 per-image results and Phase 2 statistics; `src/eval/clinicdb_examples.py` and `docs/figures/phase4_examples_clinicdb.png` (open item O1); report §2 and §4. 18 metrics and bias-analysis tests pass. | DL-40, DL-42, DL-43 |
| 2026-11-11 | `khushbakht-phase4` merged with `main` (Member 3, resolving the two conflicts): her decision-log entries renumbered DL-41 → DL-42 and DL-42 → DL-43 (DL-41 was already used on `main`) and moved above the change log; an accidental find-and-replace on her branch that had turned every "Kvasir-SEG" in the log into "Kvasir-SEG test" (including the download URL and `data/raw/` paths in DL-14, DL-26, DL-27) was not carried over; `docs/phase4_report.md` combines §1, §3, §5, §6 (Member 3) with §2, §4 (Member 2); §4.1 and DL-42 now state 2,000 bootstrap resamples, which is what `bias_check.py` uses (all eight bias tables were reproduced byte for byte by re-running it). `matplotlib==3.10.8` added to `requirements.txt` so `tests/test_bias_check.py` can import `bias_check.py` in CI (84 tests pass with only `requirements.txt` installed). | DL-41, DL-42, DL-43 |
| 2026-11-11 | Phase 4 submission package (Member 3): `docs/submissions/phase4/F26-13.pdf` (title page + 4 pages, organised by the TA's Phase 4 headings, IEEE references), `report_source.html`, `F26-13.ipynb` (executed `06_phase4_analysis.ipynb` with title cell); notebook section 6 now runs `bias_check.py` and draws `docs/figures/phase4_bias_summary.png` (C − B interval per subgroup, both clean test sets); `docs/requirements/phase4_requirements.md` checklist; README points to the package. | DL-41, DL-42, DL-43 |
| 2026-11-12 | Phase 5 planned: scope, Fallback Rule F, and box-level discrimination analysis (open items O6, O7). | DL-44, DL-45 |
| 2026-11-13 | Filter analysis script and unit tests added (`src/eval/filter_analysis.py`, `tests/test_filter_analysis.py`); box AUROC and fallback metrics generated (`docs/tables/phase5/`). | DL-44, DL-45 |
| 2026-11-14 | Gradio demo app, test suite, and deploy script added (`app/`, `tests/test_app_logic.py`); demo tested on Kvasir and ClinicDB. | DL-46 |
| 2026-11-15 | Second detector trained on Colab with seed 43 (`08_phase5_seed43_colab.ipynb`); seed comparison script and tables added (`src/eval/seed_compare.py`, `docs/tables/phase5/seed_comparison.*`); headline results replicated across seeds. | DL-47 |
| 2026-11-18 | Phase 5 report Section 1 (results, paired differences, corruptions) completed; decision log entries DL-44 to DL-47 documented; PRs #25 and #27 reviewed and merged on `kashish-phase5`. | DL-44 to DL-47 |
| 2026-11-29 | Phase 6, Member 3 (`zahra-phase6`): report sections methodology (architecture diagram, CASP algorithm), implementation and workflow, results, ablation and second seed, error analysis, reproducibility instructions, challenges and limitations; README rewritten for the final submission (setup, model files, full pipeline, analysis, demo, report build); model release `v1.0`; submission package `docs/submissions/phase6/`; Phase 6 checklist and division file. | DL-48 |
