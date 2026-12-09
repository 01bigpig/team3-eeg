"""Download only the course's 13-subject low-speed preprocessed subset."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
import requests

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = [2, 3, 5, 9, 14, 15, 17, 19, 20, 23, 24, 28, 29]
BASE = "https://s3.amazonaws.com/openneuro.org"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_subject(subject):
    prefix = f"ds005589/derivatives/preprocessed_data/sub-{subject:02d}/"
    params = {"list-type": "2", "prefix": prefix, "max-keys": 1000}
    items = []
    while True:
        r = requests.get(BASE, params=params, timeout=60)
        r.raise_for_status()
        tree = ET.fromstring(r.content)
        for node in tree.findall("s:Contents", NS):
            key = node.findtext("s:Key", namespaces=NS)
            match = re.search(r"sub-(\d+)_ses-(\d+)_task-lowSpeed_run-(\d+)_1000Hz\.(npy|json)$", key)
            if match:
                sub, ses, run, ext = match.groups()
                assert int(sub) == subject and 1 <= int(ses) <= 5 and 1 <= int(run) <= 4
                items.append({"key": key, "size": int(node.findtext("s:Size", namespaces=NS)),
                              "etag": node.findtext("s:ETag", namespaces=NS).strip('"'),
                              "last_modified": node.findtext("s:LastModified", namespaces=NS),
                              "subject": int(sub), "session": int(ses), "run": int(run), "extension": ext})
        if tree.findtext("s:IsTruncated", namespaces=NS) != "true":
            break
        params["continuation-token"] = tree.findtext("s:NextContinuationToken", namespaces=NS)
    assert len(items) == 40, (subject, len(items))
    return items


def download(item, destination):
    path = destination / item["key"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == item["size"]:
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        if md5 == item["etag"]:
            return {**item, "md5": md5, "verified": True}
    for attempt in range(5):
        try:
            md5 = hashlib.md5()
            with requests.get(f"{BASE}/{item['key']}", stream=True, timeout=(20, 90),
                              headers={"If-Match": '"' + item["etag"] + '"'}) as r:
                r.raise_for_status()
                with path.with_suffix(path.suffix + ".part").open("wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            md5.update(chunk)
            partial = path.with_suffix(path.suffix + ".part")
            if partial.stat().st_size != item["size"] or md5.hexdigest() != item["etag"]:
                raise ValueError(f"Checksum or size mismatch: {path}")
            partial.replace(path)
            return {**item, "md5": md5.hexdigest(), "verified": True}
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    destination = ROOT / "data"
    destination.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        files = [item for group in pool.map(list_subject, SUBJECTS) for item in group]
    files.sort(key=lambda x: x["key"])
    assert len(files) == 520 and sum(x["extension"] == "npy" for x in files) == 260
    manifest = {"dataset": "ds005589", "source": BASE, "subjects": SUBJECTS,
                "protocol": "lowSpeed", "sessions": {"train": [1, 2, 3], "validation": [4], "test": [5]},
                "snapshot_note": "Public S3 objects fixed by listed ETag and verified MD5; not an assertion of PSC identity.",
                "download_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files}
    (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Selected {len(files)} files, {sum(x['size'] for x in files)/1e9:.3f} GB", flush=True)
    completed = []
    start = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(download, item, destination) for item in files]
        for future in cf.as_completed(jobs):
            completed.append(future.result())
            if len(completed) % 20 == 0 or len(completed) == len(files):
                print(f"Verified {len(completed)}/{len(files)} files | {sum(x['size'] for x in completed)/1e9:.2f} GB | {time.monotonic()-start:.0f}s", flush=True)
    manifest["files"] = sorted(completed, key=lambda x: x["key"])
    manifest["download_completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Download complete; every file passed size and MD5 validation.", flush=True)


if __name__ == "__main__":
    main()
