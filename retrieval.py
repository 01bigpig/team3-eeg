"""CLIP encoding, EEG projection and retrieval metrics for the final report."""

import csv, hashlib, json, os, re
from pathlib import Path
from collections import Counter
from math import prod, exp, log
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from classification import ROOT, WaveEnergy, load

HERE = ROOT / "final_tasks"
OUT = HERE / "retrieval"
ASSETS = HERE / "course_assets"
CLIP = HERE / "model_assets/clip-vit-base-patch32"


class Corpus:
    def __init__(self):
        with (ASSETS / "captions.txt").open(encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f, delimiter="\t"))
        names = [r["image_name"].strip() for r in data]
        assert len(set(names)) == len(names)
        self.names = names
        mapping = {k: i for i, k in enumerate(names)}
        text = [" ".join(r["abstracted"].split()) for r in data]
        self.text = sorted(set(text))
        ids = {c: i for i, c in enumerate(self.text)}
        self.text_ids = np.array([ids[c] for c in text])
        with (HERE / "trial_images.csv").open() as f:
            trials = list(csv.DictReader(f))
        # Category labels are used for scoring and integrity checks only.
        lookup = {r["category"].lower(): int(r["label"]) for r in trials}
        assert len(lookup) == 20 and set(lookup.values()) == set(range(20))
        self.classes = np.array([lookup[r["category"].lower()] for r in data])
        self.records = {}
        for split in ("train", "validation", "test"):
            rows = [r for r in trials if r["split"] == split]
            n = np.array([mapping[Path(r["image_name"]).stem] for r in rows])
            subjects = np.array([int(r["subject"].split("-")[1]) for r in rows])
            assert np.array_equal(
                self.classes[n], np.load(ROOT / f"cache/{split}_y.npy")
            )
            assert np.array_equal(
                subjects, np.load(ROOT / f"cache/{split}_subjects.npy")
            )
            self.records[split] = n

    def gallery(self, split):
        images = np.unique(self.records[split])
        caps = np.unique(self.text_ids[images])
        membership = np.zeros((20, len(caps)), dtype=bool)
        membership[
            self.classes[images], np.searchsorted(caps, self.text_ids[images])
        ] = True
        return caps, membership


def extract_text():
    from transformers import AutoTokenizer, CLIPModel

    OUT.mkdir(parents=True, exist_ok=True)
    c = Corpus()
    model = CLIPModel.from_pretrained(CLIP, local_files_only=True).cuda().eval()
    tok = AutoTokenizer.from_pretrained(CLIP, local_files_only=True)
    parts = []
    with torch.inference_mode():
        for i in range(0, len(c.text), 128):
            batch = tok(
                c.text[i : i + 128],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to("cuda")
            h = model.text_model(**batch).pooler_output
            if i == 0:
                torch.testing.assert_close(
                    model.text_projection(h),
                    model.get_text_features(**batch).pooler_output,
                )
            parts.append(h.cpu())
    h = torch.cat(parts)
    proj = model.text_projection.weight.detach().cpu()
    torch.save(
        {
            "hidden": h,
            "projection": proj,
            "embeddings": F.normalize(h @ proj.T),
            "text_sha256": hashlib.sha256("\n".join(c.text).encode()).hexdigest(),
        },
        OUT / "text.pt",
    )
    print("cached text vectors", h.shape, flush=True)


def extract_images():
    from transformers import AutoProcessor, CLIPModel
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    c = Corpus()
    model = CLIPModel.from_pretrained(CLIP, local_files_only=True).cuda().eval()
    proc = AutoProcessor.from_pretrained(CLIP, local_files_only=True)
    paths = {
        p.stem: p
        for p in (ASSETS / "images").rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    }
    ids = np.unique(np.concatenate(list(c.records.values())))
    assert all(paths[c.names[k]].is_file() for k in ids)

    def decode(k):
        with Image.open(paths[c.names[k]]) as img:
            return img.convert("RGB")

    embeddings = torch.zeros(len(c.names), 512)
    with ThreadPoolExecutor(6) as pool, torch.inference_mode():
        for i in range(0, len(ids), 32):
            idx = ids[i : i + 32]
            imgs = list(pool.map(decode, idx))
            pixels = proc(images=imgs, return_tensors="pt")["pixel_values"].cuda()
            embeddings[idx] = F.normalize(
                model.get_image_features(pixel_values=pixels).pooler_output
            ).cpu()
            if i % 1024 == 0:
                print("encoded", i + len(idx), flush=True)
    assert torch.isfinite(embeddings).all()
    torch.save({"embeddings": embeddings, "used_ids": ids.tolist()}, OUT / "image.pt")


class Retrieval(nn.Module):
    def __init__(self, mode, projection):
        super().__init__()
        backbone = WaveEnergy(13, use_energy=False)
        checkpoint = ROOT / "decoder_benchmark/runs/wave_no_energy_cpu/42/best.pt"
        backbone.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        self.spatial = backbone.spatial
        self.filters = backbone.filters
        self.norm = backbone.norm
        self.readout = backbone.readout
        self.shared = nn.Sequential(nn.Linear(640, 128), nn.GELU())
        self.heads = nn.ModuleList(nn.Linear(128, 512) for _ in range(13))
        self.projection = nn.Parameter(
            projection.clone(), requires_grad=(mode == "partial")
        )
        self.mode = mode
        if mode == "lora":
            self.down = nn.Linear(512, 8, bias=False)
            self.up = nn.Linear(8, 512, bias=False)
            nn.init.zeros_(self.up.weight)

    def eeg(self, x, ids):
        z = self.spatial(x).transpose(1, 2)
        h = self.norm(torch.cat([conv(z) for conv in self.filters], dim=1))
        a, b = h.unflatten(-1, (5, 25)).split([12, 13], dim=-1)
        mean = torch.stack([a.mean(-1), b.mean(-1)], dim=-1).flatten(-2)
        f = self.shared(
            self.readout(torch.cat((mean, torch.zeros_like(mean)), dim=1).flatten(1))
        )
        ans = f.new_empty(len(f), 512)
        for s in ids.unique().tolist():
            mask = ids == s
            ans[mask] = self.heads[s](f[mask])
        return F.normalize(ans)

    def text(self, hidden):
        z = F.linear(hidden, self.projection)
        if self.mode == "lora":
            z = z + self.up(self.down(hidden)) * 2
        return F.normalize(z)


def encode_eeg(model, data, subjects):
    return torch.cat(
        [
            model.eeg(data[i : i + 256], subjects[i : i + 256])
            for i in range(0, len(data), 256)
        ]
    )


def rank(q, text, truth, labels, member):
    """Indices in truth refer to the unique gallery; ties follow canonical text ID."""
    allmetrics = []
    tops = []
    for start in range(0, len(q), 128):
        stop = min(start + 128, len(q))
        score = (q[start:stop] @ text.T).cpu().numpy()
        order = np.argsort(-score, axis=1, kind="stable")
        exact = order == truth[start:stop, None]
        cls = member[labels[start:stop, None], order]
        assert np.all(exact.sum(1) == 1) and np.all(cls.sum(1) > 0)
        reciprocal = 1 / (exact.argmax(1) + 1)
        ap = (np.cumsum(cls, axis=1) * cls / np.arange(1, order.shape[1] + 1)).sum(
            1
        ) / cls.sum(1)
        allmetrics.append(
            np.column_stack(
                [
                    *(exact[:, :k].any(1) for k in (1, 3, 5)),
                    *(cls[:, :k].any(1) for k in (1, 3, 5)),
                    reciprocal,
                    ap,
                ]
            )
        )
        tops.extend(order[:, 0].tolist())
    return np.vstack(allmetrics), np.array(tops)


def evaluate_ranking(split, modes):
    c = Corpus()
    bundle = torch.load(OUT / "text.pt", weights_only=True)
    caps, member = c.gallery(split)
    images = c.records[split]
    seen = np.unique(c.records["train"])
    names = [
        "instance_R1",
        "instance_R3",
        "instance_R5",
        "class_R1",
        "class_R3",
        "class_R5",
        "caption_MAP",
        "class_MAP",
    ]
    if any(m != "image_clip" for m in modes):
        x, _, subjects = load(split)
        ids = torch.from_numpy(
            np.searchsorted(
                np.unique(np.load(ROOT / "cache/train_subjects.npy")), subjects
            )
        )
    for mode in modes:
        folder = OUT / mode
        folder.mkdir(exist_ok=True, parents=True)
        if mode == "image_clip":
            ix = np.unique(images)
            q = torch.load(OUT / "image.pt", weights_only=True)["embeddings"][ix]
            gallery = bundle["embeddings"][caps]
        else:
            ix = images
            model = Retrieval(mode, bundle["projection"]).eval()
            model.load_state_dict(
                torch.load(
                    OUT / mode / "best.pt", weights_only=True, map_location="cpu"
                )
            )
            with torch.inference_mode():
                q = encode_eeg(model, x, ids)
                gallery = model.text(bundle["hidden"][caps])
        assert torch.isfinite(q).all() and torch.allclose(
            q.norm(dim=1), torch.ones(len(q)), atol=2e-5
        )
        target = np.searchsorted(caps, c.text_ids[ix])
        values, top = rank(q, gallery, target, c.classes[ix], member)

        def mean(v):
            return {k: float(s) for k, s in zip(names, v.mean(0))}

        unseen = ~np.isin(ix, seen)
        info = dict(
            split=split,
            queries=len(q),
            unique_images=len(np.unique(ix)),
            gallery=len(caps),
            metrics=mean(values),
            per_class={
                str(int(v)): dict(
                    n=int((c.classes[ix] == v).sum()),
                    **mean(values[c.classes[ix] == v]),
                )
                for v in np.unique(c.classes[ix])
            },
        )
        if mode != "image_clip":
            info["per_subject"] = {
                str(int(v)): dict(
                    n=int((subjects == v).sum()), **mean(values[subjects == v])
                )
                for v in np.unique(subjects)
            }
        if unseen.any():
            info["images_absent_from_training"] = dict(
                n=int(unseen.sum()), **mean(values[unseen])
            )
        info["chance_exact_R5"] = 5 / len(caps)
        info["chance_class_R5"] = float(
            np.mean(
                [
                    1
                    - prod(
                        max(0, len(caps) - int(member[g].sum()) - j) / (len(caps) - j)
                        for j in range(5)
                    )
                    for g in c.classes[ix]
                ]
            )
        )
        (folder / f"{split}_ranking.json").write_text(json.dumps(info, indent=2))
        with (folder / f"{split}_top1.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "query_row",
                    "image_index",
                    "target_caption",
                    "predicted_caption",
                    "target_class",
                ]
            )
            w.writerows(
                zip(range(len(q)), ix, c.text_ids[ix], caps[top], c.classes[ix])
            )
        print(mode, split, info["metrics"], flush=True)


def corpus_bleu(hypotheses, references):
    hits = np.zeros(4)
    total = np.zeros(4)
    hl = rl = 0
    for pred, true in zip(hypotheses, references):
        p = re.findall(r"\w+|[^\w\s]", pred.lower())
        r = re.findall(r"\w+|[^\w\s]", true.lower())
        hl += len(p)
        rl += len(r)
        for n in (1, 2, 3, 4):
            pc = Counter(zip(*(p[k:] for k in range(n))))
            rc = Counter(zip(*(r[k:] for k in range(n))))
            hits[n - 1] += sum((pc & rc).values())
            total[n - 1] += sum(pc.values())
    if min(hits) == 0:
        return 0.0
    return float(exp(min(0, 1 - rl / hl) + np.log(hits / total).mean()))


def evaluate_semantics(modes):
    from bert_score import BERTScorer

    c = Corpus()
    gallery, _ = c.gallery("test")
    bert = BERTScorer(
        model_type=str(HERE / "model_assets/roberta-base"),
        num_layers=10,
        idf=False,
        device="cuda",
        batch_size=64,
        rescale_with_baseline=False,
        use_fast_tokenizer=True,
        nthreads=1,
    )
    bert._tokenizer.model_max_length = 512
    fixed_text = torch.load(OUT / "text.pt", weights_only=True)["embeddings"]
    has_images = (OUT / "image.pt").exists()
    if has_images:
        fixed_image = torch.load(OUT / "image.pt", weights_only=True)["embeddings"]
    for mode in modes:
        gallery = (
            np.arange(len(c.text))
            if mode.endswith("/all_captions")
            else c.gallery("test")[0]
        )
        folder = OUT / mode
        rows = np.genfromtxt(
            folder / "test_top1.csv", names=True, delimiter=",", dtype=int
        )
        truth, pred, images = [
            rows[n] for n in ("target_caption", "predicted_caption", "image_index")
        ]
        assert np.array_equal(truth, c.text_ids[images])
        ref = [c.text[k] for k in truth]
        hyp = [c.text[k] for k in pred]
        cache = folder / "test_bertscore.npz"
        if cache.exists():
            with np.load(cache) as d:
                assert np.array_equal(d["truth"], truth) and np.array_equal(
                    d["pred"], pred
                )
                pr, rc, f1 = [d[k] for k in ("precision", "recall", "f1")]
        else:
            pr, rc, f1 = [a.numpy() for a in bert.score(hyp, ref)]
            np.savez_compressed(
                cache, truth=truth, pred=pred, precision=pr, recall=rc, f1=f1
            )
        assert np.isfinite(f1).all()
        res = dict(
            queries=len(rows),
            bertscore_model="roberta-base L10, no IDF, no baseline rescaling",
            bert_precision=float(pr.mean()),
            bert_recall=float(rc.mean()),
            bert_f1=float(f1.mean()),
            bert_f1_gt_0_7=float((f1 > 0.7).mean()),
            corpus_bleu4=corpus_bleu(hyp, ref),
        )
        if has_images:
            rng = np.random.default_rng(42)
            wrong = rng.choice(gallery, len(rows))
            while np.any(wrong == truth):
                m = wrong == truth
                wrong[m] = rng.choice(gallery, int(m.sum()))
            # Frozen CLIP cosine, rectified and multiplied by 2.5 (Hessel et al.).
            vec = fixed_image[images]
            for name, cap in [
                ("matched", truth),
                ("random_mismatched", wrong),
                ("retrieved", pred),
            ]:
                score = 2.5 * (vec * fixed_text[cap]).sum(1).clamp_min(0).numpy()
                res["clipscore_" + name] = dict(
                    mean=float(score.mean()),
                    sd=float(score.std()),
                    quantile_05_50_95=np.quantile(score, [0.05, 0.5, 0.95]).tolist(),
                )
                np.save(folder / f"test_clipscore_{name}.npy", score)
        (folder / "test_semantic.json").write_text(json.dumps(res, indent=2))
        print(mode, res, flush=True)
