"""Join each released EEG trial to its stimulus using snapshot 1.0.3 run order."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath
import re
import time
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE="https://s3.amazonaws.com/openneuro.org/ds005589/"
SNAP="https://raw.githubusercontent.com/OpenNeuroDatasets/ds005589/1.0.3/"

def fetch(key):
    subject,session,run=key
    stem=f"{subject}_{session}_task-lowSpeed_run-{run:02d}_image.csv"
    path=f"{subject}/{session}/{stem}"
    dest=HERE/"run_maps"/stem
    dest.parent.mkdir(exist_ok=True)
    for attempt in range(4):
        try:
            pointer=requests.get(SNAP+path,timeout=25); pointer.raise_for_status()
            match=re.search(rb"SHA256E-s(\d+)--([0-9a-f]{64})",pointer.content)
            if not match: raise ValueError(f"unrecognized snapshot pointer {path}")
            if dest.exists(): content=dest.read_bytes()
            else:
                response=requests.get(BASE+path,timeout=30);response.raise_for_status()
                content=response.content
            assert len(content)==int(match[1]) and hashlib.sha256(content).hexdigest()==match[2].decode(), path
            dest.write_bytes(content)
            rows=list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
            assert len(rows)==100
            return key,[PureWindowsPath(r["FilePath"]) for r in rows]
        except (requests.RequestException,OSError):
            if attempt==3:raise
            time.sleep(2**attempt)

def main():
    with (ROOT/"split_manifest.csv").open() as stream:manifest=list(csv.DictReader(stream))
    keys=[(r["subject"],r["session"],int(r["run"])) for r in manifest]
    with ThreadPoolExecutor(max_workers=8) as pool: maps=dict(pool.map(fetch,sorted(set(keys))))
    assert len(maps)==260
    classes=defaultdict(set)
    images=defaultdict(set)
    expected=["split","subject","session","run","trial_index","label","category","stimulus_filename","image_name"]
    rows=[]
    for key,r in zip(keys,manifest):
        pic=maps[key][int(r["trial_index"])]
        name=pic.stem.removesuffix("_resized")+pic.suffix.lower()
        category=pic.parent.name.lower()
        classes[int(r["label"])].add(category)
        images[r["split"]].add((category,name))
        rows.append({**{k:r[k] for k in expected[:6]},"category":category,"stimulus_filename":pic.name,"image_name":name})
    assert len(rows)==26000 and len(classes)==20
    assert all(len(v)==1 for v in classes.values()) and len(set.union(*classes.values()))==20,classes
    with (HERE/"trial_images.csv").open("w",newline="",encoding="utf-8") as stream:
        w=csv.DictWriter(stream,fieldnames=expected);w.writeheader();w.writerows(rows)
    info=dict(trials=len(rows),verified_run_maps=len(maps),unique_images={k:len(v) for k,v in images.items()},
              class_lookup={k:next(iter(v)) for k,v in classes.items()},train_test_shared_images=len(images["train"]&images["test"]),
              total_unique_images=len(set.union(*images.values())))
    (HERE/"mapping_summary.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info))

if __name__=="__main__":main()
