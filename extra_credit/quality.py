"""Evaluate synthetic EEG against balanced samples from real sessions, without test data."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from diffusion import ROOT,OUT
sys.path.insert(0,str(ROOT/"decoder_benchmark"))
from fuse_readouts import start_model


def main():
    torch.set_num_threads(3)
    basis=torch.load(OUT/"basis.pt",weights_only=True,map_location="cpu")
    subjects=np.load(OUT/"synthetic_subjects.npy")
    unique=np.unique(subjects)
    models=[start_model(True,13),start_model(False,13)]
    paths=[ROOT/"decoder_benchmark/runs/wave_no_energy_cpu/42/best.pt",ROOT/"decoder_benchmark/runs/readouts_v1/course/linear_vote/42/best.pt"]
    for m,path in zip(models,paths):m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True));m.eval()
    import csv
    with (ROOT/"spatial_temporal/metadata/electrodes.csv").open() as f:
        oz=[r["electrode"].lower() for r in csv.DictReader(f)].index("oz")
    rng=np.random.default_rng(20261127)
    summaries={};probes={};graphics={}
    for split in ("train","validation","synthetic"):
        folder=OUT if split=="synthetic" else ROOT/"cache"
        raw=np.load(folder/f"{split}_x.npy",mmap_mode="r")
        y=np.load(folder/f"{split}_y.npy");s=np.load(folder/f"{split}_subjects.npy")
        idx=np.concatenate([rng.choice(np.flatnonzero((s==person)&(y==category)),15,replace=False)
                            for person in unique for category in range(20)])
        assert len(idx)==len(set(idx))==3900
        psd=torch.zeros(251,dtype=torch.float64);cov=torch.zeros(122,122,dtype=torch.float64)
        erp=torch.zeros(20,50,122);pcs=[];simple=[];traces=[];correct=0
        win=torch.hann_window(500)
        with torch.inference_mode():
            for i in range(0,len(idx),64):
                ii=idx[i:i+64]
                x=torch.tensor(np.asarray(raw[ii]).reshape(-1,500,122))
                assert torch.isfinite(x).all()
                labels=torch.from_numpy(y[ii])
                ids=torch.from_numpy(np.searchsorted(unique,s[ii]))
                xb=x.reshape(-1,50,10,122).mean(2)
                p=models[0](x.reshape(-1,125,4,122).mean(2),ids).softmax(1)+models[1](xb,ids).softmax(1)
                correct+=int((p.argmax(1)==labels).sum())
                erp.index_add_(0,labels,xb)
                centered=x-x.mean(1,keepdim=True)
                flat=centered.flatten(0,1)
                cov+=(flat.T@flat).double()
                spec=torch.fft.rfft(centered*win[None,:,None],dim=1).abs().square().sum((0,2))
                psd+=spec.double()
                coeff=(basis["time_basis"].T@x@basis["spatial"]).flatten(1)
                pcs.append((coeff@basis["pcs"][:,:2]).numpy())
                simple.append(x.reshape(-1,10,50,122).mean(2).flatten(1))
                traces.extend(x[(labels==7)&(ids==0),:,oz].numpy())
        psd/=3900*122*1000*win.square().sum().item()
        psd[1:-1]*=2
        cov/=3900*500
        erp/=195
        erp-=erp.mean(0,keepdim=True)
        features=torch.cat(simple)
        probes[split]=(features,torch.tensor(y[idx]),s[idx],erp,cov)
        graphics[split]=dict(psd=psd.numpy(),pc=np.concatenate(pcs),traces=np.array(traces))
        summaries[split]=dict(n=3900,real_trained_fusion_accuracy=correct/3900,
                              temporal_rms=float(cov.diag().mean().sqrt()),
                              hz_64_to_100_power_fraction=float(psd[32:51].sum()/psd.sum()))
    # Train-size-matched probe: classification transfer to the same held-out real trials.
    vx,vy,vs,ve,vc=probes["validation"]
    for name in ("train","synthetic"):
        tx,ty,ts,erp,cov=probes[name]
        center=tx.mean(0);train=tx-center
        gram=train.T@train
        gram.diagonal().add_(train.square().sum()/len(train))
        weights=torch.linalg.solve(gram,train.T@(F.one_hot(ty,20).float()-.05))
        acc=float((((vx-center)@weights).argmax(1)==vy).float().mean())
        summaries[name].update(probe_train_this_evaluate_real_validation=acc,
                               contrast_erp_cosine_with_real_validation=float(F.cosine_similarity(erp.flatten(1),ve.flatten(1)).mean()),
                               spatial_covariance_relative_error_to_validation=float(torch.linalg.norm(cov-vc)/torch.linalg.norm(vc)))
    # Nearest training trial in a balanced 300-trial reference bank per subject.
    refs,_,ref_ids,_,_=probes["train"]
    for name in ("validation","synthetic"):
        query,_,ids,_,_=probes[name]
        hits=torch.cat([(F.normalize(query[ids==s])@F.normalize(refs[ref_ids==s]).T).max(1).values for s in unique])
        summaries[name]["median_nearest_same_subject_train_cosine"]=float(hits.median())
    (OUT/"quality.json").write_text(json.dumps(summaries,indent=2))
    np.savez_compressed(OUT/"quality_plot_data.npz",**{f"{k}_{feature}":arr for k,v in graphics.items() for feature,arr in v.items()})
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=="__main__":main()
