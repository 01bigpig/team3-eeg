"""Fetch the TA's image files via Git LFS batch and verify every SHA256."""
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

HERE=Path(__file__).resolve().parent
CACHE=HERE/"course_assets"
DATASET="nayeshag/11785-gp-eeg"
REV="6d069c3d5dfb0b03979ca66c9d4975a0fce7b0c1"
API=f"https://huggingface.co/api/datasets/{DATASET}"
BASE=f"https://huggingface.co/datasets/{DATASET}"

def tree(directory):
    url=f"{API}/tree/{REV}/{directory}?recursive=true&limit=1000"
    while url:
        r=requests.get(url,timeout=50);r.raise_for_status();yield from r.json()
        url=r.links.get("next",{}).get("url")

def valid(obj,content):
    if len(content)!=obj["size"]:return False
    if obj.get("lfs"):return hashlib.sha256(content).hexdigest()==obj["lfs"]["oid"]
    return hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()==obj["oid"]

def fetch_image(obj):
    out=CACHE/obj["path"]
    for attempt in range(4):
        try:
            r=requests.get(obj["download"],timeout=(10,45));r.raise_for_status()
            assert valid(obj,r.content),out
            out.write_bytes(r.content)
            return
        except requests.RequestException:
            if attempt==3:raise
            time.sleep(1+attempt)

def main():
    (CACHE/"images").mkdir(exist_ok=True,parents=True)
    with (HERE/"trial_images.csv").open() as f:
        needed={Path(r["image_name"]).stem for r in csv.DictReader(f)}
    allimages=[x for x in tree("images") if x["type"]=="file"]
    images=[r for r in allimages if Path(r["path"]).stem in needed]
    assert len({Path(r["path"]).stem for r in images})==len(images)==len(needed)
    (CACHE/"image_index.json").write_text(json.dumps([{k:r.get(k) for k in ("path","size","oid","lfs")} for r in images]))
    pending=[r for r in images if not (CACHE/r["path"]).exists() or not valid(r,(CACHE/r["path"]).read_bytes())]
    print(len(images),"images;",len(pending),"pending;",sum(r["size"] for r in pending)//1048576,"MiB",flush=True)
    headers={"Accept":"application/vnd.git-lfs+json","Content-Type":"application/vnd.git-lfs+json"}
    with ThreadPoolExecutor(12) as pool:
        plain=[dict(r,download=BASE+"/resolve/"+REV+"/"+r["path"]) for r in pending if not r.get("lfs")]
        list(pool.map(fetch_image,plain))
        pending=[r for r in pending if r.get("lfs")]
        for i in range(0,len(pending),100):
            chunk=pending[i:i+100]
            for attempt in range(5):
                try:
                    batch=requests.post(BASE+".git/info/lfs/objects/batch",headers=headers,json={"operation":"download","transfers":["basic"],
                        "objects":[{"oid":r["lfs"]["oid"],"size":r["size"]} for r in chunk]},timeout=40)
                    batch.raise_for_status()
                    urls={r["oid"]:r["actions"]["download"]["href"] for r in batch.json()["objects"]}
                    list(pool.map(fetch_image,[dict(r,download=urls[r["lfs"]["oid"]]) for r in chunk]))
                    break
                except requests.RequestException:
                    if attempt==4:raise
                    time.sleep(3*(attempt+1))
            if i%500==0:print("downloaded",min(i+100,len(pending)),flush=True)
    print("All needed images verified",flush=True)

if __name__=="__main__":main()
