"""Fixed seed-42 classifier evaluation; store outputs for all three course splits."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"decoder_benchmark"))
from fuse_readouts import start_model
from train_baseline import diagnostics


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    out=HERE/"classification"
    out.mkdir(exist_ok=True)
    runs=ROOT/"decoder_benchmark/runs"
    folders=[runs/"wave_no_energy_cpu/42",runs/"readouts_v1/course/linear_vote/42"]
    lock=dict(final_classifier="equal probability mixture",encoder="mean-only multiscale CNN",
              seeds=[42,42],weights=[.5,.5],epochs=[json.loads((f/"result.json").read_text())["epoch"] for f in folders],
              checkpoint_sha256=[hashlib.sha256((f/"best.pt").read_bytes()).hexdigest() for f in folders])
    lockfile=out/"locked_config.json"
    if lockfile.exists():assert json.loads(lockfile.read_text())==lock
    else:lockfile.write_text(json.dumps(lock,indent=2))
    models=[start_model(True,13).eval(),start_model(False,13).cuda().eval()]
    for m,f in zip(models,folders):m.load_state_dict(torch.load(f/"best.pt",map_location="cpu",weights_only=True))
    results={}
    training_ids=np.unique(np.load(ROOT/"cache/train_subjects.npy"))
    for split in ("train","validation","test"):
        raw=np.load(ROOT/f"cache/{split}_x.npy",mmap_mode="r")
        y=np.load(ROOT/f"cache/{split}_y.npy"); subjects=np.load(ROOT/f"cache/{split}_subjects.npy")
        assert set(training_ids)==set(subjects)
        parts=[[],[],[]]
        with torch.inference_mode():
            for i in range(0,len(y),128):
                trials=raw[i:i+128]
                sid=torch.from_numpy(np.searchsorted(training_ids,subjects[i:i+128]))
                a=torch.from_numpy(trials.reshape(-1,125,4,122).mean(2))
                b=torch.from_numpy(trials.reshape(-1,50,10,122).mean(2)).cuda()
                wave=models[0](a,sid).softmax(1)
                lin=models[1](b,sid.cuda()).softmax(1).cpu()
                for store,prob in zip(parts,(wave,lin,(wave+lin)*.5)):store.append(prob)
        for name,values in zip(["mean_cnn","linear","equal_fusion"],parts):
            probs=torch.cat(values);pred=probs.argmax(1).numpy()
            dest=out/name;dest.mkdir(exist_ok=True)
            diagnostics(dest,split,y,pred,subjects)
            if split=="validation":
                prev={"mean_cnn":folders[0],"linear":folders[1],"equal_fusion":runs/"readouts_v1/equal_fusion/course/42"}[name]
                saved=np.genfromtxt(prev/"validation_predictions.csv",delimiter=",",names=True,dtype=int)
                assert np.array_equal(saved["prediction"],pred)
            results.setdefault(name,{})[split]=dict(correct=int((pred==y).sum()),n=len(y),accuracy=float((pred==y).mean()),
                                                     nll=float(F.nll_loss(probs.clamp_min(1e-30).log(),torch.from_numpy(y))))
    fc=np.genfromtxt(ROOT/"runs/test_predictions.csv",delimiter=",",names=True,dtype=int)
    assert np.array_equal(fc["target"],y) and np.array_equal(fc["subject"],subjects)
    results["reference_fc_test"]={"n":len(y),"correct":int((fc["prediction"]==y).sum())}
    (out/"summary.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results))

if __name__=="__main__":main()
