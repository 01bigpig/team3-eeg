"""Exploratory equal-probability fusion of the retained mean CNN and the linear vote."""
import json
from pathlib import Path
import numpy as np
from readouts import Decoder, HERE, ROOT, OUT, diagnostics, torch
from multiscale import WaveEnergy, load as load_wave

DEST=OUT/"equal_fusion"


def start_model(wave,n):
    return WaveEnergy(n,use_energy=False) if wave else Decoder("linear_vote",n)


def course():
    v4,t,subjects=load_wave("validation")
    raw=np.load(ROOT/"cache/validation_x.npy",mmap_mode="r")
    v10=torch.cat([torch.from_numpy(raw[i:i+256].reshape(-1,50,10,122).mean(2)).cuda()
                   for i in range(0,len(t),256)])
    ids=torch.from_numpy(np.searchsorted(np.unique(subjects),subjects))
    for seed in (42,43,44):
        probs=[]
        for wave,x,folder,batch in [(True,v4,HERE/f"runs/wave_no_energy_cpu/{seed}",256),
                                    (False,v10,OUT/f"course/linear_vote/{seed}",512)]:
            model=start_model(wave,13).to(x.device).eval()
            model.load_state_dict(torch.load(folder/"best.pt",map_location=x.device,weights_only=True))
            si=ids.to(x.device)
            with torch.no_grad():
                prob=torch.cat([model(x[i:i+batch],si[i:i+batch]).softmax(1) for i in range(0,len(t),batch)]).cpu()
            ref=np.genfromtxt(folder/"validation_predictions.csv",names=True,delimiter=",",dtype=int)
            assert np.array_equal(ref["prediction"],prob.argmax(1).numpy())
            probs.append(prob)
        pred=(probs[0]+probs[1]).argmax(1).numpy()
        dest=DEST/f"course/{seed}"
        dest.mkdir(parents=True,exist_ok=True)
        diagnostics(dest,"validation",t.numpy(),pred,subjects)
        print("equal fusion",seed,int((pred==t.numpy()).sum()),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    course()
