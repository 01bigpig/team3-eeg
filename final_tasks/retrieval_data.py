from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ASSETS=HERE/"course_assets"
OUT=HERE/"retrieval"
CLIP=HERE/"model_assets/clip-vit-base-patch32"
OUT.mkdir(exist_ok=True)

class Corpus:
    def __init__(self):
        with (ASSETS/"captions.txt").open(encoding="utf-8-sig") as f:
            data=list(csv.DictReader(f,delimiter="\t"))
        names=[r["image_name"].strip() for r in data]
        assert len(set(names))==len(names)
        self.names=names
        mapping={k:i for i,k in enumerate(names)}
        text=[" ".join(r["abstracted"].split()) for r in data]
        self.text=sorted(set(text))
        ids={c:i for i,c in enumerate(self.text)}
        self.text_ids=np.array([ids[c] for c in text])
        categories=json.loads((HERE/"mapping_summary.json").read_text())["class_lookup"]
        lookup={name:int(label) for label,name in categories.items()}
        self.classes=np.array([lookup[r['category'].lower()] for r in data])
        self.records={}
        with (HERE/"trial_images.csv").open() as f: trials=list(csv.DictReader(f))
        for split in ("train","validation","test"):
            rows=[r for r in trials if r["split"]==split]
            n=np.array([mapping[Path(r["image_name"]).stem] for r in rows])
            subjects=np.array([int(r["subject"].split("-")[1]) for r in rows])
            assert np.array_equal(self.classes[n],np.load(ROOT/f"cache/{split}_y.npy"))
            assert np.array_equal(subjects,np.load(ROOT/f"cache/{split}_subjects.npy"))
            self.records[split]=n

    def gallery(self,split):
        images=np.unique(self.records[split])
        caps=np.unique(self.text_ids[images])
        membership=np.zeros((20,len(caps)),dtype=bool)
        membership[self.classes[images],np.searchsorted(caps,self.text_ids[images])]=True
        return caps,membership


def extract_text():
    from transformers import AutoTokenizer, CLIPModel
    c=Corpus()
    model=CLIPModel.from_pretrained(CLIP,local_files_only=True).cuda().eval()
    tok=AutoTokenizer.from_pretrained(CLIP,local_files_only=True)
    parts=[]
    with torch.inference_mode():
        for i in range(0,len(c.text),128):
            batch=tok(c.text[i:i+128],padding=True,truncation=True,max_length=77,return_tensors="pt").to("cuda")
            h=model.text_model(**batch).pooler_output
            if i==0:torch.testing.assert_close(model.text_projection(h),model.get_text_features(**batch).pooler_output)
            parts.append(h.cpu())
    h=torch.cat(parts)
    proj=model.text_projection.weight.detach().cpu()
    torch.save({"hidden":h,"projection":proj,"embeddings":F.normalize(h@proj.T),"text_sha256":hashlib.sha256("\n".join(c.text).encode()).hexdigest()},OUT/"text.pt")
    print("cached text vectors",h.shape,flush=True)


def extract_images():
    from transformers import AutoProcessor, CLIPModel
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    c=Corpus()
    model=CLIPModel.from_pretrained(CLIP,local_files_only=True).cuda().eval()
    proc=AutoProcessor.from_pretrained(CLIP,local_files_only=True)
    paths={Path(r["path"]).stem:ASSETS/r["path"] for r in json.loads((ASSETS/"image_index.json").read_text())}
    ids=np.unique(np.concatenate(list(c.records.values())))
    assert all(paths[c.names[k]].is_file() for k in ids)
    def decode(k):
        with Image.open(paths[c.names[k]]) as img:return img.convert("RGB")
    embeddings=torch.zeros(len(c.names),512)
    with ThreadPoolExecutor(6) as pool, torch.inference_mode():
        for i in range(0,len(ids),32):
            idx=ids[i:i+32]
            imgs=list(pool.map(decode,idx))
            pixels=proc(images=imgs,return_tensors="pt")["pixel_values"].cuda()
            embeddings[idx]=F.normalize(model.get_image_features(pixel_values=pixels).pooler_output).cpu()
            if i%1024==0:print("encoded",i+len(idx),flush=True)
    assert torch.isfinite(embeddings).all()
    torch.save({"embeddings":embeddings,"used_ids":ids.tolist()},OUT/"image.pt")

if __name__=="__main__":
    import sys
    torch.set_num_threads(4)
    {"text":extract_text,"images":extract_images}[sys.argv[1]]()
