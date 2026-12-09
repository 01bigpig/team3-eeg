"""Complete the 100-session low-speed Table 7 dataset without changing course data."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import re
import time
import requests

ROOT = Path(__file__).resolve().parent
COURSE = ROOT.parent
BASE = 'https://s3.amazonaws.com/openneuro.org/ds005589/'


def digest(payload, item):
    if item['path'].endswith('.npy'):
        return hashlib.sha256(payload).hexdigest()
    return hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\x00'+payload).hexdigest()


def get_file(item):
    existing = COURSE / 'data/ds005589' / item['path']
    destination = ROOT / 'data_extra/ds005589' / item['path']
    reused = existing.exists()
    path = existing if reused else destination
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                response = requests.get(BASE+item['path'], timeout=(20,90))
                response.raise_for_status()
                payload = response.content
                assert len(payload) == item['expected_size'] and digest(payload, item) == item['expected_digest']
                partial = path.with_suffix(path.suffix+'.part')
                partial.write_bytes(payload)
                partial.replace(path)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    payload = path.read_bytes()
    assert len(payload)==item['expected_size'] and digest(payload,item)==item['expected_digest'], str(path)
    return {**item, 'local_path': str(path), 'reused_course_file': reused, 'verified': True}


def main():
    items = json.loads((ROOT / 'expected_files.json').read_text())
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(get_file, items))
    assert len(files) == 800
    manifest = dict(files=files, files_verified=len(files), sessions=100, subjects=32)
    (ROOT / 'file_manifest.json').write_text(json.dumps(manifest))
    commit = 'b8d85cfd22d8922273de4c094b9829aa1252ed8f'
    url = f'https://raw.githubusercontent.com/xuesn/EEGDataset/{commit}/technical_validate/'
    for name in ['dataset_iva23.py', 'train.py', 'model/model_fc.py']:
        out = ROOT / 'reference' / name
        out.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url + name, timeout=45)
        response.raise_for_status()
        out.write_bytes(response.content)

if __name__ == '__main__':
    main()
