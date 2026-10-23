# Team 3: EEG visual classification

Hanlei Wu · 11-685 midterm project

[Midterm report](report/Team3_Midterm_Report.pdf) · [MSS dataset paper](https://doi.org/10.1038/s41597-025-04843-x)

This is a compact release of the code used for the course experiments: an FC baseline,
a temporal CNN with electrode identity/position attention, and a paired temporal-resolution pilot.
The proposed models currently perform near chance; no improvement over FC is claimed.

## Contents

- `download_data.py`, `prepare_data.py`: verified public data download and train-only preprocessing.
- `baseline.py`, `train_baseline.py`: two FC configurations; validation selection and one selected test evaluation.
- `spatial_temporal/`: shared temporal CNN, electrode attention, cap geometry, and three validation configurations.
- `temporal_resolution/`: matched 10/50-token, 12-epoch validation pilot.
- `results/`: small aggregate result tables, confusion matrices and training histories from the actual runs.
- `report/`: five-page PDF, LaTeX source, prebuilt tables and figures.
- `midterm.ipynb`: a short reproduction companion, not the original execution log.

Raw EEG, normalized caches, checkpoints, per-trial prediction dumps, copied author code,
large audit logs and temporary files are excluded. Training recreates its output directories locally.
The model and optimization routines retain the original experiment behavior; release cleanup removes
local audit bookkeeping and derives the same normalized coordinates from a readable CSV.

## Setup

Use Python 3.11 or newer and a CUDA-capable PyTorch installation. Reported training used
PyTorch 2.11.0+cu128 on an RTX 5080 Laptop GPU. The scripts preload the normalized splits onto
GPU; allow approximately 8 GB of free VRAM and 14 GB of local disk space for data/cache.

```bash
python -m pip install -r requirements.txt
```

If your PyTorch installation lacks CUDA support, install the matching CUDA build using the
[official PyTorch installer](https://pytorch.org/get-started/locally/). Results can vary across
hardware/software environments; exact score equality is not guaranteed.

## Data and split

Public [OpenNeuro ds005589, snapshot 1.0.3](https://openneuro.org/datasets/ds005589/versions/1.0.3):
subjects 02, 03, 05, 09, 14, 15, 17, 19, 20, 23, 24, 28, 29; lowSpeed only.
Each trial is `[time=500, channels=122]`, with class IDs 0–19. The public release's JSON
contains labels and its array axis order differs from the course handout's description.

| Split | Sessions | Trials |
|---|---|---:|
| Train | 01–03 | 15,600 |
| Validation | 04 | 5,200 |
| Test | 05 | 5,200 |

The session IDs are our chronological implementation of the course's 3/1/1 rule.
Training statistics alone determine centering, clipping at ±500 microvolts and standardization.
The downloader verifies 520 objects against recorded snapshot hashes; changed public objects
are rejected. This is not a claim of byte identity with the course PSC copy.

```bash
python download_data.py
python prepare_data.py
```

Electrode order and xyz coordinates are provided in `spatial_temporal/metadata/electrodes.csv`.
They describe shared cap geometry verified across 259 available headers. One missing training-run
header (subject 03/session 03/run 01) uses the matching template; see `provenance.json`.
No participant-specific head locations or raw recordings are included.

## Run the experiments

Run commands from the repository root. Existing run directories are never overwritten.

```bash
# FC-A/B: seed 42, Adam, batch 256, max 100 epochs, patience 15.
python train_baseline.py

# CNN/ATT/POS: seed 42, AdamW, batch 128, max 30 epochs, patience 8; validation only.
python spatial_temporal/train_preliminary.py

# T10/T50: matched initialization/order, exactly 12 epochs; validation only.
python temporal_resolution/run_test.py
```

Only the FC configuration selected on validation is evaluated on test. The CNN experiments
can run independently once preprocessing has completed. Selection maximizes validation accuracy,
with lower validation loss breaking ties. Each run saves configuration, history, checkpoint,
per-subject accuracy, confusion matrix and predictions under its own ignored `runs/` directory.

Small implementation checks (CUDA required; do not train on the dataset):

```bash
python train_baseline.py --smoke-only
python spatial_temporal/train_preliminary.py --check-only
python temporal_resolution/run_test.py --check-only
```

## Recorded results

| ID | Configuration | Selected/total epochs | Validation | Test |
|---|---|---|---:|---:|
| FC-A | FC, learning rate 5e-5 | 17/32 | 8.85% | — |
| FC-B | FC, learning rate 1e-4 | 13/28 | 9.00% | 9.52% |
| CNN | Temporal CNN | 8/16 | 5.48% | — |
| ATT | CNN + channel attention | 3/11 | 5.17% | — |
| POS | CNN + coordinates/distance attention | 3/11 | 5.04% | — |
| T10 | Paired 10-token control | 4/12 | 5.00% | — |
| T50 | Paired 50-token model | 8/12 | 5.40% | — |

All validation/test splits have 5,200 trials, with 400 per subject. T10 is a new paired control,
not the earlier POS run. T50 preserves more time tokens with matched parameter count and receptive
fields; the +0.40-point difference is a short, single-seed observation. FC and CNN training budgets,
capacity and heads differ, so their comparison is not an isolated attention ablation.

## Separate paper-code replication

The report also summarizes a separate run of the [original author's implementation](https://github.com/xuesn/EEGDataset/tree/b8d85cfd22d8922273de4c094b9829aa1252ed8f),
not the course FC code: 32 subjects/100 sessions, runs 01–03 train and 04 evaluate within each
session, independent model per session, seed 42, full-batch Adam 5e-5, 100 epochs. The original
loader separately normalizes splits; the original model applies Softmax before cross-entropy.
Evaluation precedes each update; the author summary selects the maximum logged evaluation score.
Mean: 10.92%, compared with 10.81% in paper Table 7; last-evaluation mean: 7.78%.
`results/paper_replication.csv` preserves the 100 session-level results. The author's source and
extra 32-subject data are not bundled, and the compact course training entry points do not rerun
that separate protocol. See the linked pinned implementation for the original procedure.

## Report

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error midterm_report.tex
pdflatex -interaction=nonstopmode -halt-on-error midterm_report.tex
```

Prebuilt figure/table files are included; LaTeX compilation needs no EEG data or BibTeX.
The original `neurips_2019.sty` is preserved. The private repository URL appears in the report;
graders need repository access to open it. Code/notebook upload requirements remain governed by
the course submission page. This repository contains no original participant recordings.
