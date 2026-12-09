"""Conditional diffusion and training-budget-matched augmentation evaluation."""

import csv, json, math, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from classification import ROOT, start_model, diagnostics, write_csv

HERE = ROOT / "extra_credit"
OUT = HERE / "outputs"
CONFIG = {
    "seed": 2026,
    "ddpm_steps": 100,
    "optimization_steps": 4000,
    "batch_size": 192,
    "learning_rate": 0.0003,
    "ema_decay": 0.995,
}
PROTOCOL = {
    "validation_seeds": [42, 43, 44],
    "test_seed": 42,
    "cnn_lr": 0.0007,
    "linear_lr": 0.0003,
    "weight_decay": 0.01,
}
ARMS = ["real_resampled", "real_plus_diffusion"]
SUBJECTS = np.array([2, 3, 5, 9, 14, 15, 17, 19, 20, 23, 24, 28, 29])


def dct_basis(n, k, device):
    phase = (
        (torch.arange(n, device=device, dtype=torch.float64)[:, None] + 0.5)
        * torch.arange(k, device=device, dtype=torch.float64)
        * math.pi
        / n
    )
    b = phase.cos() * math.sqrt(2 / n)
    b[:, 0] /= math.sqrt(2)
    return b.float()


class Denoiser(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer(
            "frequencies", torch.exp(torch.linspace(0, -math.log(10000), 64))
        )
        self.time = nn.Sequential(nn.Linear(128, 384), nn.SiLU(), nn.Linear(384, 384))
        self.classes = nn.Embedding(20, 384)
        self.subjects = nn.Embedding(13, 384)
        self.input = nn.Linear(d, 384)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(384),
                nn.SiLU(),
                nn.Linear(384, 512),
                nn.SiLU(),
                nn.Linear(512, 384),
            )
            for _ in range(3)
        )
        self.output = nn.Linear(384, d)

    def forward(self, z, t, y, s):
        angle = t[:, None] * self.frequencies
        cond = (
            self.time(torch.cat((angle.sin(), angle.cos()), 1))
            + self.classes(y)
            + self.subjects(s)
        )
        h = self.input(z)
        for block in self.blocks:
            h = h + block(h + cond)
        return self.output(h)


def make_latents(device):
    raw = np.load(ROOT / "cache/train_x.npy", mmap_mode="r")
    labels = torch.from_numpy(np.load(ROOT / "cache/train_y.npy")).to(device)
    subjects, indices = np.unique(
        np.load(ROOT / "cache/train_subjects.npy"), return_inverse=True
    )
    sid = torch.from_numpy(indices).to(device)
    groups = sid * 20 + labels
    assert (
        len(labels) == 15600 and len(subjects) == 13 and (groups.bincount() == 60).all()
    )
    time_basis = dct_basis(500, 64, device)
    temporal = torch.empty(len(raw), 64, 122, device=device)
    total_energy = 0.0
    for i in range(0, len(raw), 256):
        x = torch.tensor(
            np.asarray(raw[i : i + 256]).reshape(-1, 500, 122), device=device
        )
        temporal[i : i + len(x)] = time_basis.T @ x
        total_energy += float(x.square().sum())
    flat = temporal.flatten(0, 1)
    _, spatial = torch.linalg.eigh((flat.T @ flat) / len(flat))
    spatial = spatial[:, -48:].contiguous()
    z = (temporal @ spatial).flatten(1)
    del temporal, flat
    group_means = torch.stack([z[groups == g].mean(0) for g in range(260)]).reshape(
        13, 20, -1
    )
    main = (
        group_means.mean(1, keepdim=True)
        + group_means.mean(0, keepdim=True)
        - group_means.mean((0, 1))
    )
    templates = (main + (group_means - main) / 3).flatten(0, 1)
    residual = z - templates[groups]
    center = residual.mean(0)
    residual -= center
    eig, v = torch.linalg.eigh((residual.T @ residual) / len(residual))
    pcs = v[:, -384:].flip(1).contiguous()
    scale = eig[-384:].flip(0).clamp_min(1e-6).sqrt()
    code = (residual @ pcs) / scale
    mse = float((residual - (code * scale) @ pcs.T).square().sum())
    retained = (float(z.square().sum()) - mse) / total_energy
    basis = dict(
        time_basis=time_basis,
        spatial=spatial,
        templates=templates,
        residual_center=center,
        pcs=pcs,
        scale=scale,
    )
    torch.save({k: v.cpu() for k, v in basis.items()}, OUT / "basis.pt")
    (OUT / "basis_info.json").write_text(
        json.dumps(
            {
                "train_n": len(raw),
                "captured_training_squared_energy_fraction": retained,
                "original_subjects": subjects.tolist(),
            },
            indent=2,
        )
    )
    return code, labels, sid, subjects, basis


def schedule(device):
    n = CONFIG["ddpm_steps"]
    u = torch.arange(n + 1, dtype=torch.float64, device=device) / n
    curve = torch.cos((u + 0.008) / 1.008 * math.pi / 2).square()
    beta = (1 - curve[1:] / curve[:-1]).clamp(1e-6, 0.999).float()
    alpha = 1 - beta
    return beta, alpha, alpha.cumprod(0)


def load(split, branch, device):
    base = OUT if split == "synthetic" else ROOT / "cache"
    x = np.load(base / f"{split}_x.npy", mmap_mode="r")
    width = 4 if branch == "cnn" else 10
    values = torch.empty(len(x), 500 // width, 122, device=device)
    for i in range(0, len(x), 128):
        values[i : i + 128] = torch.from_numpy(
            x[i : i + 128].reshape(-1, 500 // width, width, 122).mean(2)
        ).to(device)
    y = torch.from_numpy(np.load(base / f"{split}_y.npy")).to(device)
    sub = np.load(base / f"{split}_subjects.npy")
    assert set(sub) == set(SUBJECTS)
    return values, y, torch.from_numpy(np.searchsorted(SUBJECTS, sub)).to(device)


@torch.inference_mode()
def predict(m, x, ids):
    m.eval()
    return torch.cat(
        [m(x[i : i + 256], ids[i : i + 256]) for i in range(0, len(x), 256)]
    )


def evaluate_pairs():
    # Called after all validation checkpoints are fixed. Only the prespecified seed is tested.
    v_y = np.load(ROOT / "cache/validation_y.npy")
    v_s = np.load(ROOT / "cache/validation_subjects.npy")
    rows = []
    for seed in PROTOCOL["validation_seeds"]:
        for branch in ("cnn", "linear"):
            cfg = [
                json.loads(
                    (OUT / "runs" / a / str(seed) / branch / "result.json").read_text()
                )
                for a in ARMS
            ]
            assert (
                cfg[0]["initialization"] == cfg[1]["initialization"]
                and cfg[0]["slot_order"] == cfg[1]["slot_order"]
            )
        for arm in ARMS:
            folder = OUT / "runs" / arm / str(seed)
            probs = []
            for b in ("cnn", "linear"):
                probs.append(np.load(folder / b / "validation_prob.npy"))
            pred = (probs[0] + probs[1]).argmax(1)
            diagnostics(folder, "validation", v_y, pred, v_s)
            rows.append(
                [
                    seed,
                    arm,
                    "validation",
                    len(pred),
                    int((pred == v_y).sum()),
                    float((pred == v_y).mean()),
                ]
            )
    seed = PROTOCOL["test_seed"]
    probabilities = {a: [] for a in ARMS}
    for branch in ("cnn", "linear"):
        dev = "cpu" if branch == "cnn" else "cuda"
        x, y, s = load("test", branch, dev)
        for a in ARMS:
            folder = OUT / "runs" / a / str(seed) / branch
            m = start_model(branch == "cnn", 13).to(dev)
            m.load_state_dict(
                torch.load(folder / "best.pt", weights_only=True, map_location=dev)
            )
            probs = predict(m, x, s).softmax(1).cpu().numpy()
            probabilities[a].append(probs)
            diagnostics(
                folder,
                "test",
                y.cpu().numpy(),
                probs.argmax(1),
                SUBJECTS[s.cpu().numpy()],
            )
    for a, ps in probabilities.items():
        pred = (ps[0] + ps[1]).argmax(1)
        truth = y.cpu().numpy()
        diagnostics(
            OUT / "runs" / a / str(seed), "test", truth, pred, SUBJECTS[s.cpu().numpy()]
        )
        rows.append(
            [
                seed,
                a,
                "test",
                len(y),
                int((pred == truth).sum()),
                float((pred == truth).mean()),
            ]
        )
    write_csv(
        OUT / "fusion_results.csv",
        ["seed", "training_arm", "split", "n", "correct", "accuracy"],
        rows,
    )
    print(rows, flush=True)


def spectrum_quality():
    """Identical balanced sampling and power estimate used for the reported 64–100 Hz fractions."""
    rng = np.random.default_rng(20261127)
    results = {}
    for split in ("train", "validation", "synthetic"):
        folder = OUT if split == "synthetic" else ROOT / "cache"
        raw = np.load(folder / f"{split}_x.npy", mmap_mode="r")
        y, s = (np.load(folder / f"{split}_{k}.npy") for k in ("y", "subjects"))
        idx = np.concatenate(
            [
                rng.choice(np.flatnonzero((s == who) & (y == label)), 15, replace=False)
                for who in SUBJECTS
                for label in range(20)
            ]
        )
        psd = torch.zeros(251, dtype=torch.float64)
        window = torch.hann_window(500)
        for i in range(0, len(idx), 64):
            x = torch.tensor(np.asarray(raw[idx[i : i + 64]]).reshape(-1, 500, 122))
            centered = x - x.mean(1, keepdim=True)
            psd += (
                torch.fft.rfft(centered * window[None, :, None], dim=1)
                .abs()
                .square()
                .sum((0, 2))
                .double()
            )
        psd /= len(idx) * 122 * 1000 * window.square().sum().item()
        psd[1:-1] *= 2
        results[split] = float(psd[32:51].sum() / psd.sum())
    return results
