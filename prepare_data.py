"""Audit course splits and fit preprocessing using training sessions only."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from download_data import ROOT, SUBJECTS

SPLITS = {"train": [1, 2, 3], "validation": [4], "test": [5]}


def main():
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    manifest_path = ROOT / "data/download_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest.get("download_completed_utc"), "Download not yet complete"
    assert len(manifest["files"]) == 520 and all(f.get("verified") for f in manifest["files"])
    paths = sorted((ROOT / "data/ds005589/derivatives/preprocessed_data").glob("sub-*/ses-*/*lowSpeed*.npy"))
    assert len(paths) == 260
    records = {name: [] for name in SPLITS}
    for path in paths:
        sub = int(path.parent.parent.name.split("-")[1])
        ses = int(path.parent.name.split("-")[1])
        run = int(path.name.split("run-")[1][:2])
        assert sub in SUBJECTS
        split = next(k for k, values in SPLITS.items() if ses in values)
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        y = np.asarray(json.loads(path.with_suffix(".json").read_text()), dtype=np.int64)
        assert x.shape == (100, 500, 122) and x.dtype == np.float32, (path, x.shape, x.dtype)
        assert y.shape == (100,) and np.all((y >= 0) & (y < 20))
        assert np.isfinite(x).all(), str(path)
        records[split].append((path, y, sub, ses, run))

    # First pass: train-only feature mean. Source units are microvolts.
    train_n = sum(len(y) for _, y, *_ in records["train"])
    total = np.zeros(61000, dtype=np.float64)
    for path, y, *_ in records["train"]:
        total += np.load(path).reshape(-1, 61000).sum(axis=0, dtype=np.float64)
    center = total / train_n
    # Reference-inspired centered clipping followed by feature standardization.
    total.fill(0)
    square = np.zeros_like(total)
    for path, y, *_ in records["train"]:
        x = np.load(path).reshape(-1, 61000).astype(np.float64)
        x = np.clip(x - center, -500, 500)
        total += x.sum(axis=0)
        square += (x * x).sum(axis=0)
    mean = total / train_n
    std = np.sqrt(np.maximum(square / train_n - mean ** 2, 0))
    constant = int(np.count_nonzero(std < 1e-6))
    std = np.maximum(std, 1e-6)
    np.savez(cache / "normalization.npz", center=center, mean=mean, std=std,
             fit_sessions=np.array(SPLITS["train"]), clip_uv=np.array(500.0))
    rows = []
    summary = {"subjects": SUBJECTS, "sessions": SPLITS, "source_shape": [100, 500, 122],
               "flatten_order": "time,channel (matches author FC input)",
               "normalization": "Fit on pooled TRAIN only: subtract per-feature mean, clip +/-500 uV, standardize using clipped train mean/std; freeze for validation/test.",
               "constant_features": constant,
               "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "splits": {}}
    for split, entries in records.items():
        n = sum(len(y) for _, y, *_ in entries)
        xout = np.lib.format.open_memmap(cache / f"{split}_x.npy", mode="w+", dtype=np.float32, shape=(n, 61000))
        labels, subjects = [], []
        offset = 0
        for path, y, sub, ses, run in entries:
            x = np.load(path).reshape(-1, 61000).astype(np.float64)
            z = (np.clip(x - center, -500, 500) - mean) / std
            assert np.isfinite(z).all()
            xout[offset:offset + len(y)] = z.astype(np.float32)
            for trial, label in enumerate(y):
                rows.append({"split": split, "subject": f"sub-{sub:02d}", "session": f"ses-{ses:02d}",
                             "run": run, "trial_index": trial, "label": int(label),
                             "source": path.relative_to(ROOT).as_posix()})
            labels.extend(y.tolist())
            subjects.extend([sub] * len(y))
            offset += len(y)
        xout.flush()
        del xout
        np.save(cache / f"{split}_y.npy", np.array(labels, dtype=np.int64))
        np.save(cache / f"{split}_subjects.npy", np.array(subjects, dtype=np.int64))
        summary["splits"][split] = {"trials": n, "runs": len(entries),
                                   "per_class": np.bincount(labels, minlength=20).tolist(),
                                   "per_subject": {f"sub-{sub:02d}": subjects.count(sub) for sub in SUBJECTS}}
        print(f"{split}: {n} trials, {len(entries)} runs, finite normalized data", flush=True)
    assert [summary["splits"][s]["trials"] for s in SPLITS] == [15600, 5200, 5200]
    keys = [(r["subject"], r["session"], r["run"], r["trial_index"]) for r in rows]
    assert len(set(keys)) == len(keys) == 26000
    with (ROOT / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "data_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Audit passed: 13 subjects, 65 sessions, 260 runs, 26000 trials; disjoint session splits.", flush=True)


if __name__ == "__main__":
    main()
