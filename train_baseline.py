"""Two predeclared validation experiments; test only the selected checkpoint."""
import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from baseline import FCBaseline

ROOT = Path(__file__).resolve().parent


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
        xt[start:start+512] = torch.from_numpy(np.array(x[start:start+512], copy=True)).to(device)
    y = torch.from_numpy(np.load(ROOT / f"cache/{name}_y.npy")).to(device)
    return xt, y


@torch.no_grad()
def evaluate(model, x, y, batch_size=512, return_predictions=False):
    model.eval()
    loss_sum = 0.0
    correct = 0
    predictions = []
    for start in range(0, len(y), batch_size):
        logits = model(x[start:start+batch_size])
        target = y[start:start+batch_size]
        loss_sum += nn.functional.cross_entropy(logits, target, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == target).sum().item()
        if return_predictions:
            predictions.extend(pred.cpu().tolist())
    result = {"loss": loss_sum / len(y), "accuracy": correct / len(y), "correct": correct, "n": len(y)}
    return (result, np.array(predictions)) if return_predictions else result


def diagnostics(output, prefix, targets, predictions, subjects):
    cm = np.zeros((20, 20), dtype=np.int64)
    np.add.at(cm, (targets, predictions), 1)
    assert cm.sum() == len(targets)
    np.savetxt(output / f"{prefix}_confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    per_subject = []
    for sub in sorted(set(subjects.tolist())):
        mask = subjects == sub
        per_subject.append({"subject": f"sub-{sub:02d}", "n": int(mask.sum()),
                            "correct": int((targets[mask] == predictions[mask]).sum()),
                            "accuracy": float((targets[mask] == predictions[mask]).mean())})
    with (output / f"{prefix}_per_subject.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_subject[0]))
        writer.writeheader(); writer.writerows(per_subject)
    with (output / f"{prefix}_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f); writer.writerow(["split_row", "subject", "target", "prediction"])
        writer.writerows(zip(range(len(targets)), subjects.tolist(), targets.tolist(), predictions.tolist()))
    return per_subject


def smoke_check(device):
    seed_all(7)
    model = FCBaseline().to(device)
    x = torch.randn(16, 61000, device=device)
    y = torch.arange(16, device=device) % 20
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(12):
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        assert torch.isfinite(loss)
        loss.backward(); optimizer.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.2, losses
    print(f"Smoke check passed: tiny-batch CE {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
    del model, optimizer, x, y
    torch.cuda.empty_cache()


def train_one(name, lr, args, train, validation, device):
    output = ROOT / "runs" / name
    output.mkdir(parents=True, exist_ok=False)
    seed_all(args.seed)
    model = FCBaseline().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    config = {"architecture": "FC(61000,256)-BatchNorm-ReLU-FC(256,20)", "head": "shared across subjects",
              "learning_rate": lr, "batch_size": args.batch_size, "max_epochs": args.epochs,
              "patience": args.patience, "seed": args.seed, "optimizer": "Adam", "weight_decay": 0,
              "loss": "cross_entropy_from_logits", "parameter_count": sum(p.numel() for p in model.parameters()),
              "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "python": platform.python_version(),
              "tf32": True, "split_manifest_sha256": hashlib.sha256((ROOT / "split_manifest.csv").read_bytes()).hexdigest(),
              "normalization_sha256": hashlib.sha256((ROOT / "cache/normalization.npz").read_bytes()).hexdigest()}
    (output / "config.json").write_text(json.dumps(config, indent=2))
    x, y = train; vx, vy = validation
    best_key, best_epoch, history = None, 0, []
    started = time.monotonic()
    log = (output / "history.csv").open("w", newline="")
    fields = ["epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy", "elapsed_seconds"]
    writer = csv.DictWriter(log, fieldnames=fields); writer.writeheader()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(y), device=device)
        total_loss, correct = 0.0, 0
        for idx in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            loss = nn.functional.cross_entropy(logits, y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward(); optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.detach().argmax(1) == y[idx]).sum().item()
        val = evaluate(model, vx, vy)
        row = dict(zip(fields, [epoch, total_loss/len(y), correct/len(y), val["loss"], val["accuracy"], time.monotonic()-started]))
        history.append(row); writer.writerow(row); log.flush()
        key = (val["accuracy"], -val["loss"])
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch, "validation": val}, output / "best.pt")
        print(f"{name} epoch={epoch:03d} train={100*row['train_accuracy']:.2f}% val={100*val['accuracy']:.2f}% loss={val['loss']:.4f} best_epoch={best_epoch} elapsed={row['elapsed_seconds']:.0f}s", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    log.close()
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    metrics, predictions = evaluate(model, vx, vy, return_predictions=True)
    diagnostics(output, "validation", vy.cpu().numpy(), predictions, np.load(ROOT / "cache/validation_subjects.npy"))
    result = {"run": name, "learning_rate": lr, "best_epoch": best_epoch, "epochs_run": len(history),
              "validation": metrics, "duration_seconds": time.monotonic()-started}
    (output / "result.json").write_text(json.dumps(result, indent=2))
    del model, optimizer, checkpoint
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU execution expected; no CUDA device available")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    smoke_check(device)
    if args.smoke_only:
        return
    assert (ROOT / "data_audit.json").exists()
    print("Loading normalized train/validation data to GPU", flush=True)
    train, validation = load_split("train", device), load_split("validation", device)
    results = [train_one("fc_lr5e-5", 5e-5, args, train, validation, device),
               train_one("fc_lr1e-4", 1e-4, args, train, validation, device)]
    selected = max(results, key=lambda r: (r["validation"]["accuracy"], -r["validation"]["loss"]))
    # Freeze selection before loading test data. No test-based checkpoint or LR selection.
    selection = {"criterion": "validation accuracy; lower validation CE breaks ties", "selected_run": selected["run"], "runs": results}
    (ROOT / "runs/selection.json").write_text(json.dumps(selection, indent=2))
    del train
    torch.cuda.empty_cache()
    test_x, test_y = load_split("test", device)
    model = FCBaseline().to(device)
    checkpoint = torch.load(ROOT / "runs" / selected["run"] / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_metrics, predictions = evaluate(model, test_x, test_y, return_predictions=True)
    subjects = diagnostics(ROOT / "runs", "test", test_y.cpu().numpy(), predictions, np.load(ROOT / "cache/test_subjects.npy"))
    summary = {**selection, "test": test_metrics, "test_per_subject": subjects, "chance_accuracy": 0.05,
               "limitations": ["Public OpenNeuro subset has not been byte-compared with PSC course files.",
                               "Paper architecture adapted to course cross-session split and pooled-subject training.",
                               "One seed per configuration; no uncertainty estimate across training seeds."]}
    (ROOT / "runs/summary.json").write_text(json.dumps(summary, indent=2))
    print(f"COMPLETE: selected {selected['run']} | test {test_metrics['correct']}/{test_metrics['n']} = {100*test_metrics['accuracy']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
