from pathlib import Path
import hashlib
import json
import requests
import time

ROOT=Path(__file__).resolve().parent/"model_assets"
REVISIONS = {'openai/clip-vit-base-patch32': '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268', 'FacebookAI/roberta-base': 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'}

def download(repo, names):
    r=requests.get(f"https://huggingface.co/api/models/{repo}/revision/{REVISIONS[repo]}",params={"blobs":"true"},timeout=30)
    r.raise_for_status();meta=r.json()
    files={x["rfilename"]:x for x in meta["siblings"]}
    directory=ROOT/repo.split("/")[-1];directory.mkdir(parents=True,exist_ok=True)
    for f in names:
        item=files[f];p=directory/f
        digest=item.get("lfs",{}).get("sha256")
        def valid(path):
            if not path.exists() or path.stat().st_size!=item["size"]:return False
            if not digest:return True
            with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()==digest
        if valid(p):continue
        for attempt in range(4):
            try:
                with requests.get(f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{f}",params={"download":"true"},stream=True,timeout=(15,90)) as response:
                    response.raise_for_status()
                    tmp=p.with_suffix(p.suffix+".part")
                    with tmp.open("wb") as dest:
                        for block in response.iter_content(2**20):dest.write(block)
                    assert valid(tmp),f
                    tmp.replace(p)
                break
            except requests.RequestException:
                if attempt==3:raise
                time.sleep(3+attempt)
        print(repo,f,p.stat().st_size,flush=True)
    (directory/"source_revision.json").write_text(json.dumps({"repo":repo,"revision":meta["sha"]}))

if __name__=="__main__":
    download("openai/clip-vit-base-patch32",["config.json","preprocessor_config.json","tokenizer.json","merges.txt","vocab.json","special_tokens_map.json","tokenizer_config.json","pytorch_model.bin"])
    download("FacebookAI/roberta-base",["config.json","tokenizer.json","merges.txt","vocab.json","model.safetensors"])
