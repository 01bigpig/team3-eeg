"""Course-only two-scale temporal convolution with signed and energy features."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from run import ROOT, HERE, diagnostics, write_csv


class WaveEnergy(nn.Module):
    def __init__(self, subjects, *, use_energy=True):
        super().__init__()
        self.use_energy = use_energy
        self.spatial = nn.Linear(122, 16, bias=False)
        self.filters = nn.ModuleList(nn.Conv1d(16,16,k,padding=k//2,groups=16,bias=False)
                                     for k in (5,17))
        self.norm = nn.BatchNorm1d(32)
        self.readout = nn.Sequential(nn.LayerNorm(640),nn.Dropout(.45))
        self.shared = nn.Linear(640,20)
        self.offset = nn.Parameter(torch.zeros(subjects,640,20))

    def forward(self,x,ids):
        z = self.spatial(x).transpose(1,2)
        h = self.norm(torch.cat([conv(z) for conv in self.filters],dim=1))
        # Ten adjacent intervals of 12 or 13 samples cover the whole trial.
        first, second = h.unflatten(-1,(5,25)).split([12,13],dim=-1)
        mean = torch.stack([first.mean(-1),second.mean(-1)],dim=-1).flatten(-2)
        power = torch.stack([first.square().mean(-1),second.square().mean(-1)],dim=-1).flatten(-2).log1p()
        if not self.use_energy:
            power = torch.zeros_like(power)
        f = self.readout(torch.cat([mean,power],dim=1).flatten(1))
        offsets = F.linear(f,self.offset.transpose(1,2).reshape(-1,640)).unflatten(1,(-1,20))
        return self.shared(f) + offsets[torch.arange(len(ids),device=ids.device),ids]


def load(split):
    p=ROOT/"cache"
    raw=np.load(p/f"{split}_x.npy",mmap_mode="r")
    features=torch.empty(len(raw),125,122)
    for i in range(0,len(raw),256):
        features[i:i+256]=torch.from_numpy(raw[i:i+256].reshape(-1,125,4,122).mean(2))
    return features, torch.from_numpy(np.load(p/f"{split}_y.npy")), np.load(p/f"{split}_subjects.npy")


def main(use_energy=True):
    out=HERE/"runs"/("wave_energy_cpu" if use_energy else "wave_no_energy_cpu")
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    x,y,s=load("train")
    v,t,subjects=load("validation")
    ids,vi=[torch.from_numpy(np.searchsorted(np.unique(s),a)) for a in (s,subjects)]
    rows=[]
    for seed in (42,43,44):
        torch.manual_seed(seed)
        model=WaveEnergy(len(np.unique(s)), use_energy=use_energy)
        opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.01)
        best=(-1,-float("inf"))
        folder=out/str(seed)
        if (folder/"result.json").exists():
            rows.append(json.loads((folder/"result.json").read_text()))
            continue
        folder.mkdir(exist_ok=True)
        hist=[]
        for epoch in range(1,31):
            model.train()
            for idx in torch.randperm(len(y)).split(128):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(x[idx],ids[idx]),y[idx]).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                z=torch.cat([model(v[i:i+256],vi[i:i+256]) for i in range(0,len(v),256)])
                pred=z.argmax(1)
                key=int((pred==t).sum()),-float(F.cross_entropy(z,t))
            hist.append((epoch,key[0],-key[1]))
            if key>best:
                best=key
                chosen=epoch
                predictions=pred.cpu().numpy().copy()
                torch.save(model.state_dict(),folder/"best.pt")
            if epoch%10==0:print("wave-energy",seed,epoch,"best",best[0],flush=True)
        write_csv(folder/"history.csv",["epoch","correct","ce"],hist)
        diagnostics(folder,"validation",t.cpu().numpy(),predictions,subjects)
        rows.append(dict(seed=seed,correct=best[0],epoch=chosen,n=len(t)))
        (folder/"result.json").write_text(json.dumps(rows[-1],indent=2))
        (out/"summary.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-energy", action="store_true", help="Zero the energy features throughout training and evaluation.")
    main(use_energy=not parser.parse_args().no_energy)
