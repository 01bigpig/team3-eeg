"""Compare the energy ablation with the retained full model on matched trials."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUTPUT = RUNS / "wave_no_energy_cpu"


def read_run(folder):
    pred = np.genfromtxt(folder / "validation_predictions.csv", delimiter=",", names=True, dtype=int)
    cm = np.loadtxt(folder / "validation_confusion_matrix.csv", delimiter=",", dtype=int)
    history = np.genfromtxt(folder / "history.csv", delimiter=",", names=True)
    with (folder / "result.json").open() as stream:
        result = json.load(stream)
    correct = pred["target"] == pred["prediction"]
    assert np.array_equal(pred["split_row"], np.arange(5200))
    assert np.array_equal(np.bincount(pred["target"]), np.full(20, 260))
    assert np.array_equal(np.unique(pred["subject"],return_counts=True)[1], np.full(13, 400))
    rebuilt = np.zeros((20,20), dtype=int)
    np.add.at(rebuilt, (pred["target"], pred["prediction"]), 1)
    assert np.array_equal(rebuilt, cm)
    assert np.array_equal(history["epoch"], np.arange(1,31))
    best = max(history, key=lambda row: (row["correct"], -row["ce"]))
    assert result["correct"] == correct.sum() == best["correct"]
    assert result["epoch"] == best["epoch"]
    return pred, correct, result, history


def write_rows(filename, rows):
    with (OUTPUT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    totals, by_subject = [], []
    for seed in (42,43,44):
        f, cf, rf, hf = read_run(RUNS / "wave_energy_cpu" / str(seed))
        z, cz, rz, hz = read_run(OUTPUT / str(seed))
        for col in ("split_row","subject","target"):
            assert np.array_equal(f[col],z[col])
        delta = cf.astype(int)-cz.astype(int)
        totals.append(dict(seed=seed, full_epoch=rf["epoch"], zero_epoch=rz["epoch"],
                           full_correct=rf["correct"], zero_correct=rz["correct"],
                           full_gain_trials=int(delta.sum()), full_gain_pp=100*delta.mean(),
                           only_full_correct=int((delta==1).sum()), only_zero_correct=int((delta==-1).sum()),
                           full_epoch30_correct=int(hf[-1]["correct"]), zero_epoch30_correct=int(hz[-1]["correct"])))
        for subject in np.unique(f["subject"]):
            mask=f["subject"]==subject
            by_subject.append(dict(seed=seed,subject=int(subject),n=int(mask.sum()),
                                   full_correct=int(cf[mask].sum()),zero_correct=int(cz[mask].sum()),
                                   full_gain_pp=100*delta[mask].mean()))
    write_rows("paired_seeds.csv",totals)
    write_rows("paired_subjects.csv",by_subject)
    full = np.mean([r["full_correct"] for r in totals])/52
    zero = np.mean([r["zero_correct"] for r in totals])/52
    final_delta = np.mean([r["full_epoch30_correct"]-r["zero_epoch30_correct"] for r in totals])/52
    lines = ["# Energy-feature ablation on MSS low-speed EEG", "",
             "Both arms were trained from scratch on sessions 01–03, with 30 epochs and the same seed-specific initialization, batch ordering, optimizer, dropout and checkpoint rule. The full-arm results come from the retained completed CPU runs. The control zeros the 320 log-power features before the shared LayerNorm during training and evaluation, preserving 320 signed-mean features and the 640-dimensional readout.",
             "", "Validation uses the same 5,200 trials from session 04 for each seed. Select the epoch with highest validation accuracy and use lower validation cross-entropy to break ties.", "",
             "| Seed | Full epoch | Control epoch | Full accuracy | Zero-energy accuracy | Full minus control (pp) |",
             "|---:|---:|---:|---:|---:|---:|"]
    for r in totals:
        lines.append(f"| {r['seed']} | {r['full_epoch']} | {r['zero_epoch']} | {r['full_correct']/52:.2f}% | {r['zero_correct']/52:.2f}% | {r['full_gain_pp']:+.2f} |")
    lines += [f"| Mean | | | {full:.2f}% | {zero:.2f}% | {full-zero:+.2f} |", "",
              f"At fixed epoch 30, the mean paired difference was {final_delta:+.2f} percentage points.",
              "The contrast measures the total effect of adding energy in this architecture, including its effect on LayerNorm and downstream optimization. All seeds share one validation session. No course test examples were evaluated for this ablation.",
              "", "The paired seed and subject tables accompany the per-run predictions, histories, confusion matrices and selected checkpoints."]
    (OUTPUT / "RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[6:14]))
