"""Three trainable decoders for signed EEG sampled in 10-ms bins."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from run import ROOT, HERE, diagnostics, write_csv

MODELS=("linear_vote",)
OUT=HERE/"runs/readouts_v1"


class Decoder(nn.Module):
    def __init__(self,name,subjects):
        super().__init__()
        self.name=name
        self.subjects=subjects
        self.dropout=nn.Dropout(.25)
        if name=="patch_mlp":
            self.patch=nn.Sequential(nn.Linear(1220,128),nn.BatchNorm1d(128),nn.GELU())
            self.global_head=nn.Linear(640,20)
            local_size=640
        else:
            self.global_head=nn.Linear(6100,20)
            nn.init.zeros_(self.global_head.weight)
            nn.init.zeros_(self.global_head.bias)
            local_size=610
        if subjects>1:
            self.offset=nn.Parameter(torch.zeros(subjects*20,local_size))
        if name=="bilinear_vote":
            self.project=nn.Linear(122,64,bias=False)
            self.cov_norm=nn.BatchNorm1d(160)
            self.cov_head=nn.Linear(160,20,bias=False)
            nn.init.zeros_(self.cov_head.weight)

    def forward(self,x,ids):
        windows=x.reshape(-1,5,10,122)
        if self.name=="patch_mlp":
            local=self.dropout(self.patch(windows.reshape(-1,1220)).reshape(-1,640))
            scores=self.global_head(local)
        else:
            scores=self.global_head(self.dropout(x.flatten(1)))
            local=windows.mean(2).flatten(1)
        if self.subjects>1:
            offsets=F.linear(local,self.offset).reshape(-1,self.subjects,20)
            scores=scores+.5*offsets[torch.arange(len(ids),device=x.device),ids]
        if self.name=="bilinear_vote":
            fluctuations=windows-windows.mean(2,keepdim=True)
            left,right=self.project(fluctuations).chunk(2,dim=-1)
            covariance=(left*right).mean(2).flatten(1)
            scores=scores+self.cov_head(self.cov_norm(covariance))
        return scores


def fit(name,data,seed,paper,dest):
    x,y,ids,v,t,vi=data
    subjects=int(ids.max())+1
    torch.manual_seed(seed)
    model=Decoder(name,subjects).to(x.device)
    opt=(torch.optim.Adam(model.parameters(),lr=5e-5) if paper else
         torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01))
    best=(-1,-np.inf)
    hist=[]
    @torch.no_grad()
    def score(epoch):
        nonlocal best,selected,chosen
        model.eval()
        logits=torch.cat([model(v[k:k+512],vi[k:k+512]) for k in range(0,len(t),512)])
        pred=logits.argmax(1)
        loss=float(F.cross_entropy(logits,t))
        assert np.isfinite(loss)
        correct=int((pred==t).sum())
        hist.append([epoch,correct,loss])
        key=(correct,0 if paper else -loss)
        if key>best:
            best=key
            selected=pred.cpu().numpy().copy()
            chosen=epoch
            if not paper:torch.save(model.state_dict(),dest/"best.pt")
        return pred
    selected,chosen=None,None
    dest.mkdir(exist_ok=True,parents=True)
    for epoch in range(100 if paper else 30):
        if paper:last=score(epoch)
        model.train()
        g=torch.Generator(device=x.device).manual_seed(seed+1000+epoch)
        order=torch.randperm(len(y),device=x.device,generator=g)
        for idx in order.split(len(y) if paper else 128):
            opt.zero_grad(set_to_none=True)
            z=model(x[idx],ids[idx])
            loss=F.cross_entropy(z.softmax(1),F.one_hot(y[idx],20).float()) if paper else F.cross_entropy(z,y[idx])
            loss.backward()
            opt.step()
        if not paper:last=score(epoch+1)
    truth=t.cpu().numpy()
    last=last.cpu().numpy()
    write_csv(dest/"history.csv",["epoch","correct","ce_logits"],hist)
    write_csv(dest/"predictions.csv",["target","selected","last"],zip(truth,selected,last))
    if not paper:
        diagnostics(dest,"validation",truth,selected,np.load(ROOT/"cache/validation_subjects.npy"))
    result=dict(correct=int((selected==truth).sum()),n=len(t),last_correct=int((last==truth).sum()),
                epoch=chosen,parameters=sum(p.numel() for p in model.parameters()))
    pending=dest/"pending.json"
    pending.write_text(json.dumps(result))
    pending.replace(dest/"result.json")
    return result


def course():
    def load(split):
        p=ROOT/"cache"
        raw=np.load(p/f"{split}_x.npy",mmap_mode="r")
        x=torch.cat([torch.from_numpy(raw[i:i+256].reshape(-1,50,10,122).mean(2)).cuda()
                     for i in range(0,len(raw),256)])
        y=torch.from_numpy(np.load(p/f"{split}_y.npy")).cuda()
        s=np.load(p/f"{split}_subjects.npy")
        return x,y,s
    x,y,s=load("train")
    v,t,u=load("validation")
    assert len(x)==15600 and len(t)==5200 and set(s)==set(u)
    ids,vi=[torch.from_numpy(np.searchsorted(np.unique(s),q)).cuda() for q in (s,u)]
    for seed in (42,43,44):
        for name in MODELS:
            dest=OUT/"course"/name/str(seed)
            if (dest/"result.json").exists():continue
            r=fit(name,(x,y,ids,v,t,vi),seed,False,dest)
            print(name,seed,r,flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    course()
