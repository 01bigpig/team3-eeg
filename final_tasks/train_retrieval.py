"""Three matched EEG-to-caption training runs. Text towers share fixed lower layers."""
import hashlib
import json
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from retrieval_data import Corpus, HERE, ROOT, OUT
sys.path.insert(0,str(ROOT/"decoder_benchmark"))
from multiscale import WaveEnergy,load
from run import write_csv


class Retrieval(nn.Module):
    def __init__(self,mode,projection):
        super().__init__()
        backbone=WaveEnergy(13,use_energy=False)
        checkpoint=ROOT/"decoder_benchmark/runs/wave_no_energy_cpu/42/best.pt"
        backbone.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        self.spatial=backbone.spatial
        self.filters=backbone.filters
        self.norm=backbone.norm
        self.readout=backbone.readout
        self.shared=nn.Sequential(nn.Linear(640,128),nn.GELU())
        self.heads=nn.ModuleList(nn.Linear(128,512) for _ in range(13))
        self.projection=nn.Parameter(projection.clone(),requires_grad=(mode=="partial"))
        self.mode=mode
        if mode=="lora":
            self.down=nn.Linear(512,8,bias=False)
            self.up=nn.Linear(8,512,bias=False)
            nn.init.zeros_(self.up.weight)

    def eeg(self,x,ids):
        z=self.spatial(x).transpose(1,2)
        h=self.norm(torch.cat([conv(z) for conv in self.filters],dim=1))
        a,b=h.unflatten(-1,(5,25)).split([12,13],dim=-1)
        mean=torch.stack([a.mean(-1),b.mean(-1)],dim=-1).flatten(-2)
        f=self.shared(self.readout(torch.cat((mean,torch.zeros_like(mean)),dim=1).flatten(1)))
        ans=f.new_empty(len(f),512)
        for s in ids.unique().tolist():
            mask=ids==s
            ans[mask]=self.heads[s](f[mask])
        return F.normalize(ans)

    def text(self,hidden):
        z=F.linear(hidden,self.projection)
        if self.mode=="lora":z=z+self.up(self.down(hidden))*2
        return F.normalize(z)


def encode_eeg(model,data,subjects):
    return torch.cat([model.eeg(data[i:i+256],subjects[i:i+256]) for i in range(0,len(data),256)])


def objective(q,features,ids):
    scores=q@features.T/.07
    positive=ids[:,None]==ids[None,:]
    ce=(scores.logsumexp(1)-scores.masked_fill(~positive,-torch.inf).logsumexp(1)).mean()
    return ce+.5*(1-(q*features).sum(1)).mean()


def main():
    torch.set_num_threads(4)
    corpus=Corpus()
    bundle=torch.load(OUT/"text.pt",weights_only=True)
    assert bundle["text_sha256"]==hashlib.sha256("\n".join(corpus.text).encode()).hexdigest()
    hidden=bundle["hidden"]
    # CPU keeps model training independent of graphics-driver availability.
    x,y,s=load("train");v,vy,vs=load("validation")
    subject_ids=np.unique(s)
    ids,vi=[torch.from_numpy(np.searchsorted(subject_ids,k)) for k in (s,vs)]
    train_caps=torch.tensor(corpus.text_ids[corpus.records["train"]])
    val_caps=torch.tensor(corpus.text_ids[corpus.records["validation"]])
    gallery,membership=corpus.gallery("validation")
    gallery=torch.from_numpy(gallery)
    for mode in ("frozen","partial","lora"):
        folder=OUT/mode;folder.mkdir(exist_ok=True)
        if (folder/"result.json").is_file():continue
        torch.manual_seed(42)
        model=Retrieval(mode,bundle["projection"])
        text_params=[p for n,p in model.named_parameters() if n.startswith(("projection","up.","down.")) and p.requires_grad]
        eeg_params=[p for n,p in model.named_parameters() if not n.startswith(("projection","up.","down.")) and p.requires_grad]
        groups=[{"params":eeg_params,"lr":.0003}]
        if text_params:groups.append({"params":text_params,"lr":.0001})
        opt=torch.optim.AdamW(groups,weight_decay=.01)
        best=None;history=[]
        torch.manual_seed(1000)
        for epoch in range(1,13):
            model.train()
            order=torch.randperm(len(y),generator=torch.Generator().manual_seed(1042+epoch))
            total=0.
            for ix in order.split(128):
                cap=train_caps[ix]
                opt.zero_grad(set_to_none=True)
                loss=objective(model.eeg(x[ix],ids[ix]),model.text(hidden[cap]),cap)
                assert torch.isfinite(loss)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                total+=float(loss.detach())*len(ix)
            model.eval()
            with torch.no_grad():
                q=encode_eeg(model,v,vi)
                text=model.text(hidden[gallery])
                sims=q@text.T
                top=sims.topk(5,dim=1).indices
                exact=int((gallery[top]==val_caps[:,None]).any(1).sum())
                class_hits=int(membership[vy.numpy()[:,None],top.numpy()].any(1).sum())
                pos=(q*model.text(hidden[val_caps])).sum(1)
                val_ce=float(((sims/.07).logsumexp(1)-pos/.07).mean())
            key=(exact,class_hits,-val_ce)
            history.append((epoch,total/len(y),val_ce,exact/len(v),class_hits/len(v)))
            if best is None or key>best:
                best=key;selected=epoch
                torch.save(model.state_dict(),folder/"best.pt")
            write_csv(folder/"history.csv",["epoch","train_objective","val_gallery_ce","val_exact_R5","val_class_R5"],history)
            if epoch%3==0:print(mode,epoch,exact,class_hits,flush=True)
        result=dict(mode=mode,seed=42,epochs=12,selected_epoch=selected,trainable_eeg=sum(p.numel() for p in eeg_params),
                    trainable_text=sum(p.numel() for p in text_params),validation_queries=len(v),validation_exact_R5=best[0]/len(v),
                    val_class_R5=best[1]/len(v),selection="max exact R5, then class R5, then lower gallery CE")
        (folder/"result.json").write_text(json.dumps(result,indent=2));print(result,flush=True)

if __name__=="__main__":main()
