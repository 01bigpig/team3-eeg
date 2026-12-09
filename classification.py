"""EEG classification models and their data loaders."""

import csv
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "decoder_benchmark"
OUT = HERE / "runs" / "readouts_v1"
DATA_DIR = ROOT / "cache"


class FCBaseline(nn.Module):
    def __init__(self, input_features=61000, hidden_features=256, classes=20):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.hidden = nn.Linear(input_features, hidden_features)
        self.normalization = nn.BatchNorm1d(hidden_features)
        self.activation = nn.ReLU()
        self.classifier = nn.Linear(hidden_features, classes)

    def forward(self, eeg):
        features = self.activation(self.normalization(self.hidden(self.flatten(eeg))))
        # CrossEntropyLoss expects logits; apply softmax only for probabilities.
        return self.classifier(features)

    @torch.no_grad()
    def probabilities(self, eeg):
        return self(eeg).softmax(dim=-1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(name, device):
    x = np.load(ROOT / f"cache/{name}_x.npy", mmap_mode="r")
    # Copy once to GPU; this avoids Windows DataLoader worker and disk overhead.
    xt = torch.empty(x.shape, dtype=torch.float32, device=device)
    for start in range(0, len(x), 512):
        xt[start : start + 512] = torch.from_numpy(
            np.array(x[start : start + 512], copy=True)
        ).to(device)
    y = torch.from_numpy(np.load(ROOT / f"cache/{name}_y.npy")).to(device)
    return xt, y


@torch.no_grad()
def evaluate(model, x, y, batch_size=512, return_predictions=False):
    model.eval()
    loss_sum = 0.0
    correct = 0
    predictions = []
    for start in range(0, len(y), batch_size):
        logits = model(x[start : start + batch_size])
        target = y[start : start + batch_size]
        loss_sum += nn.functional.cross_entropy(logits, target, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == target).sum().item()
        if return_predictions:
            predictions.extend(pred.cpu().tolist())
    result = {
        "loss": loss_sum / len(y),
        "accuracy": correct / len(y),
        "correct": correct,
        "n": len(y),
    }
    return (result, np.array(predictions)) if return_predictions else result


def diagnostics(output, prefix, targets, predictions, subjects):
    cm = np.zeros((20, 20), dtype=np.int64)
    np.add.at(cm, (targets, predictions), 1)
    assert cm.sum() == len(targets)
    np.savetxt(output / f"{prefix}_confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    per_subject = []
    for sub in sorted(set(subjects.tolist())):
        mask = subjects == sub
        per_subject.append(
            {
                "subject": f"sub-{sub:02d}",
                "n": int(mask.sum()),
                "correct": int((targets[mask] == predictions[mask]).sum()),
                "accuracy": float((targets[mask] == predictions[mask]).mean()),
            }
        )
    with (output / f"{prefix}_per_subject.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_subject[0]))
        writer.writeheader()
        writer.writerows(per_subject)
    with (output / f"{prefix}_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split_row", "subject", "target", "prediction"])
        writer.writerows(
            zip(
                range(len(targets)),
                subjects.tolist(),
                targets.tolist(),
                predictions.tolist(),
            )
        )
    return per_subject


def smoke_check(device):
    seed_all(7)
    model = FCBaseline().to(device)
    x = torch.randn(16, 61000, device=device)
    y = torch.arange(16, device=device) % 20
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(12):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.2, losses
    print(
        f"Smoke check passed: tiny-batch CE {losses[0]:.4f} -> {losses[-1]:.4f}",
        flush=True,
    )
    del model, optimizer, x, y
    torch.cuda.empty_cache()


def write_csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(columns)
        w.writerows(rows)


class WaveEnergy(nn.Module):
    def __init__(self, subjects, *, use_energy=True):
        super().__init__()
        self.use_energy = use_energy
        self.spatial = nn.Linear(122, 16, bias=False)
        self.filters = nn.ModuleList(
            nn.Conv1d(16, 16, k, padding=k // 2, groups=16, bias=False) for k in (5, 17)
        )
        self.norm = nn.BatchNorm1d(32)
        self.readout = nn.Sequential(nn.LayerNorm(640), nn.Dropout(0.45))
        self.shared = nn.Linear(640, 20)
        self.offset = nn.Parameter(torch.zeros(subjects, 640, 20))

    def forward(self, x, ids):
        z = self.spatial(x).transpose(1, 2)
        h = self.norm(torch.cat([conv(z) for conv in self.filters], dim=1))
        # Ten adjacent intervals of 12 or 13 samples cover the whole trial.
        first, second = h.unflatten(-1, (5, 25)).split([12, 13], dim=-1)
        mean = torch.stack([first.mean(-1), second.mean(-1)], dim=-1).flatten(-2)
        power = (
            torch.stack([first.square().mean(-1), second.square().mean(-1)], dim=-1)
            .flatten(-2)
            .log1p()
        )
        if not self.use_energy:
            power = torch.zeros_like(power)
        f = self.readout(torch.cat([mean, power], dim=1).flatten(1))
        offsets = F.linear(f, self.offset.transpose(1, 2).reshape(-1, 640)).unflatten(
            1, (-1, 20)
        )
        return self.shared(f) + offsets[torch.arange(len(ids), device=ids.device), ids]


def load(split):
    p = ROOT / "cache"
    raw = np.load(p / f"{split}_x.npy", mmap_mode="r")
    features = torch.empty(len(raw), 125, 122)
    for i in range(0, len(raw), 256):
        features[i : i + 256] = torch.from_numpy(
            raw[i : i + 256].reshape(-1, 125, 4, 122).mean(2)
        )
    return (
        features,
        torch.from_numpy(np.load(p / f"{split}_y.npy")),
        np.load(p / f"{split}_subjects.npy"),
    )


class Decoder(nn.Module):
    """10-ms shared linear scores plus 100-ms participant-specific scores."""

    def __init__(self, name, subjects):
        super().__init__()
        assert name == "linear_vote"
        self.subjects = subjects
        self.dropout = nn.Dropout(0.25)
        self.global_head = nn.Linear(6100, 20)
        nn.init.zeros_(self.global_head.weight)
        nn.init.zeros_(self.global_head.bias)
        if subjects > 1:
            self.offset = nn.Parameter(torch.zeros(subjects * 20, 610))

    def forward(self, x, ids):
        windows = x.reshape(-1, 5, 10, 122)
        scores = self.global_head(self.dropout(x.flatten(1)))
        if self.subjects > 1:
            local = windows.mean(2).flatten(1)
            offsets = F.linear(local, self.offset).reshape(-1, self.subjects, 20)
            scores = (
                scores + 0.5 * offsets[torch.arange(len(ids), device=x.device), ids]
            )
        return scores


def start_model(wave, n):
    return WaveEnergy(n, use_energy=False) if wave else Decoder("linear_vote", n)


def evaluate_classification():
    import hashlib, json

    HERE = ROOT / "final_tasks"
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    out = HERE / "classification"
    out.mkdir(exist_ok=True, parents=True)
    runs = ROOT / "decoder_benchmark/runs"
    folders = [
        runs / "wave_no_energy_cpu/42",
        runs / "readouts_v1/course/linear_vote/42",
    ]
    lock = dict(
        final_classifier="equal probability mixture",
        encoder="mean-only multiscale CNN",
        seeds=[42, 42],
        weights=[0.5, 0.5],
        epochs=[json.loads((f / "result.json").read_text())["epoch"] for f in folders],
        checkpoint_sha256=[
            hashlib.sha256((f / "best.pt").read_bytes()).hexdigest() for f in folders
        ],
    )
    lockfile = out / "locked_config.json"
    if lockfile.exists():
        assert json.loads(lockfile.read_text()) == lock
    else:
        lockfile.write_text(json.dumps(lock, indent=2))
    models = [start_model(True, 13).eval(), start_model(False, 13).cuda().eval()]
    for m, f in zip(models, folders):
        m.load_state_dict(
            torch.load(f / "best.pt", map_location="cpu", weights_only=True)
        )
    results = {}
    training_ids = np.unique(np.load(ROOT / "cache/train_subjects.npy"))
    for split in ("train", "validation", "test"):
        raw = np.load(ROOT / f"cache/{split}_x.npy", mmap_mode="r")
        y = np.load(ROOT / f"cache/{split}_y.npy")
        subjects = np.load(ROOT / f"cache/{split}_subjects.npy")
        assert set(training_ids) == set(subjects)
        parts = [[], [], []]
        with torch.inference_mode():
            for i in range(0, len(y), 128):
                trials = raw[i : i + 128]
                sid = torch.from_numpy(
                    np.searchsorted(training_ids, subjects[i : i + 128])
                )
                a = torch.from_numpy(trials.reshape(-1, 125, 4, 122).mean(2))
                b = torch.from_numpy(trials.reshape(-1, 50, 10, 122).mean(2)).cuda()
                wave = models[0](a, sid).softmax(1)
                lin = models[1](b, sid.cuda()).softmax(1).cpu()
                for store, prob in zip(parts, (wave, lin, (wave + lin) * 0.5)):
                    store.append(prob)
        for name, values in zip(["mean_cnn", "linear", "equal_fusion"], parts):
            probs = torch.cat(values)
            pred = probs.argmax(1).numpy()
            dest = out / name
            dest.mkdir(exist_ok=True)
            diagnostics(dest, split, y, pred, subjects)
            if split == "validation" and name != "equal_fusion":
                saved_folder = folders[0 if name == "mean_cnn" else 1]
                saved = np.genfromtxt(
                    saved_folder / "validation_predictions.csv",
                    names=True,
                    delimiter=",",
                    dtype=int,
                )
                assert np.array_equal(saved["prediction"], pred)
            results.setdefault(name, {})[split] = dict(
                correct=int((pred == y).sum()),
                n=len(y),
                accuracy=float((pred == y).mean()),
                nll=float(
                    F.nll_loss(probs.clamp_min(1e-30).log(), torch.from_numpy(y))
                ),
            )
    fc = np.genfromtxt(
        ROOT / "runs/test_predictions.csv", delimiter=",", names=True, dtype=int
    )
    assert np.array_equal(fc["target"], y) and np.array_equal(fc["subject"], subjects)
    results["reference_fc_test"] = {
        "n": len(y),
        "correct": int((fc["prediction"] == y).sum()),
    }
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))
