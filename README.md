# Team 3 — EEG classification and description retrieval

Hanlei Wu · 11-685 guided project.

## Final report experiments

Open [final_project.ipynb](final_project.ipynb) from the root of a fresh checkout with a CUDA-enabled Python 3.12 kernel. Install the GPU build of PyTorch 2.11 for your hardware, then run `python -m pip install -r requirements-final.txt` in that environment. Use the notebook cells in order. The training loops for the course FC, multiscale CNN, linear decoder, EEG-to-text models and diffusion experiments run in the notebook. Its final cell independently displays the original archived metrics.

The notebook was assembled from the modules used for the reported experiments. It gives the paper reproduction its own section and credits the authors' implementation. The course split, preprocessing, paired seeds, checkpoint rules and test selection follow the original runs. Use the repository-local `cache/` for the complete final pipeline. Reproducing from a clean checkout downloads the EEG subset, image/text assets and pretrained weights. Generated arrays, weights and report PDFs stay outside git.

## Midterm classification experiments

- `baseline.py`, `train_baseline.py`: FC baseline, validation selection and selected test evaluation.
- `spatial_temporal/`: temporal CNN, electrode attention and three validation configurations.
- `temporal_resolution/`: paired 10/50-token validation experiment.

## Inputs

Supply preprocessed arrays in `cache/`, or set `EEG_DATA_DIR` to their directory:

- `{train,validation,test}_x.npy`: float32 `[N,61000]`, flattened in time/channel order.
- `{train,validation,test}_y.npy`: int64 `[N]`, class IDs 0–19.
- `{train,validation,test}_subjects.npy`: int64 `[N]`, original subject IDs.

Subjects: 02, 03, 05, 09, 14, 15, 17, 19, 20, 23, 24, 28, 29; MSS lowSpeed.
Sessions 01–03 train, 04 validation, 05 test. Inputs must use training-only feature
centering, clipping at ±500 microvolts, and standardization of the clipped values;
apply the same statistics to validation/test. Data download/preparation are outside
this repository. CNN experiments require only train/validation arrays.

`spatial_temporal/metadata/electrodes.csv` is required model input: the 122-channel
shared cap layout in array order, not participant-specific locations. It matches
259 available headers; subject 03/session 03/run 01 uses an inferred matching template.

## Run

Requires Python 3.11+, NumPy and CUDA-enabled PyTorch (reported: 2.11.0+cu128).
From the repository root, with roughly 8 GB free VRAM:

```bash
python train_baseline.py
python spatial_temporal/train_preliminary.py
python temporal_resolution/run_test.py
```

Each entry point saves histories, checkpoints, per-subject accuracy and confusion
matrices under its ignored `runs/` folder. Existing runs are not overwritten.
Only the validation-selected FC is tested; CNN and temporal pilots use validation only.

Baseline reference: [Xue et al., MSS](https://doi.org/10.1038/s41597-025-04843-x).
The course FC adapts the paper to the session split above, logits-based cross-entropy,
minibatch training and train-only normalization. The final notebook also includes
the separate paper-code replication, retrieval, and augmentation experiments.
