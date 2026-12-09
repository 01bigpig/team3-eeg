"""Paired real-only and real-plus-synthetic retraining of the previously locked fusion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch.nn import functional as F
from diffusion import HERE, ROOT, OUT
sys.path.insert(0,str(ROOT/"decoder_benchmark"))
from fuse_readouts import start_model
from run import diagnostics, write_csv

PROTOCOL=json.loads((HERE/"protocol.json").read_text())
SUBJECTS=np.unique(np.load(ROOT/"cache/train_subjects.npy"))
ARMS=PROTOCOL["decoder_arms"]


def load(split,branch,device):
    base=OUT if split=="synthetic" else ROOT/"cache"
    x=np.load(base/f"{split}_x.npy",mmap_mode="r")
    width=4 if branch=="cnn" else 10
    values=torch.empty(len(x),500//width,122,device=device)
    for i in range(0,len(x),128):
        values[i:i+128]=torch.from_numpy(x[i:i+128].reshape(-1,500//width,width,122).mean(2)).to(device)
    y=torch.from_numpy(np.load(base/f"{split}_y.npy")).to(device)
    sub=np.load(base/f"{split}_subjects.npy")
    assert set(sub)==set(SUBJECTS)
    return values,y,torch.from_numpy(np.searchsorted(SUBJECTS,sub)).to(device)


@torch.inference_mode()
def predict(m,x,ids):
    m.eval()
    return torch.cat([m(x[i:i+256],ids[i:i+256]) for i in range(0,len(x),256)])


def run(branch):
    dev="cpu" if branch=="cnn" else "cuda"
    torch.set_num_threads(4);torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    real,y,s=load("train",branch,dev)
    gen,gy,gs=load("synthetic",branch,dev)
    v,vy,vs=load("validation",branch,dev)
    assert len(y)==15600 and len(gy)==3900 and len(vy)==5200
    x=torch.cat([real,gen])
    del real,gen
    labels=torch.cat([y,gy]);subjects=torch.cat([s,gs])
    groups=(s.cpu()*20+y.cpu())
    pools=torch.stack([torch.where(groups==i)[0] for i in range(260)])
    extra_groups=gs.cpu()*20+gy.cpu()
    assert pools.shape==(260,60) and (extra_groups.bincount()==15).all()
    lr=PROTOCOL["cnn_lr" if branch=="cnn" else "linear_lr"]
    for seed in PROTOCOL["validation_seeds"]:
        for arm in ARMS:
            folder=OUT/"runs"/arm/str(seed)/branch
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/"result.json").is_file():continue
            torch.manual_seed(seed)
            model=start_model(branch=="cnn",13).to(dev)
            init=hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
            hist=[];best=(-1,-float("inf"));schedule=hashlib.sha256()
            for ep in range(1,31):
                g=torch.Generator().manual_seed(seed*1000+ep)
                samples=pools[extra_groups,torch.randint(60,(3900,),generator=g)]
                order=torch.randperm(len(labels),generator=g)
                schedule.update(order.numpy().tobytes())
                extra=samples if arm=="real_resampled" else torch.arange(15600,19500)
                indices=torch.cat([torch.arange(15600),extra])[order].to(dev)
                assert torch.equal(labels[indices],labels[order.to(dev)]) and torch.equal(subjects[indices],subjects[order.to(dev)])
                model.train();loss_sum=0.;hits=0
                for ix in indices.split(128):
                    opt.zero_grad(set_to_none=True)
                    z=model(x[ix],subjects[ix])
                    loss=F.cross_entropy(z,labels[ix])
                    assert torch.isfinite(loss)
                    loss.backward();opt.step()
                    loss_sum+=float(loss.detach())*len(ix);hits+=int((z.argmax(1)==labels[ix]).sum())
                z=predict(model,v,vs);ce=float(F.cross_entropy(z,vy));correct=int((z.argmax(1)==vy).sum())
                hist.append((ep,loss_sum/19500,hits/19500,ce,correct))
                if (correct,-ce)>best:
                    best=(correct,-ce);epoch=ep;torch.save(model.state_dict(),folder/"best.pt")
                if ep%10==0:print(branch,seed,arm,ep,"best",best[0],flush=True)
            write_csv(folder/"history.csv",["epoch","train_ce","online_accuracy","validation_ce","validation_correct"],hist)
            model.load_state_dict(torch.load(folder/"best.pt",map_location=dev,weights_only=True))
            z=predict(model,v,vs);p=z.softmax(1).cpu().numpy()
            assert int((p.argmax(1)==vy.cpu().numpy()).sum())==best[0]
            np.save(folder/"validation_prob.npy",p)
            result=dict(seed=seed,arm=arm,branch=branch,epoch=epoch,correct=best[0],ce=-best[1],
                        initialization=init,slot_order=schedule.hexdigest(),batches_per_epoch=153)
            (folder/"result.json").write_text(json.dumps(result,indent=2))


def evaluate_pairs():
    # Called after all validation checkpoints are fixed. Only the prespecified seed is tested.
    v_y=np.load(ROOT/"cache/validation_y.npy");v_s=np.load(ROOT/"cache/validation_subjects.npy")
    rows=[]
    for seed in PROTOCOL["validation_seeds"]:
        for branch in ("cnn","linear"):
            cfg=[json.loads((OUT/"runs"/a/str(seed)/branch/"result.json").read_text()) for a in ARMS]
            assert cfg[0]["initialization"]==cfg[1]["initialization"] and cfg[0]["slot_order"]==cfg[1]["slot_order"]
        for arm in ARMS:
            folder=OUT/"runs"/arm/str(seed);probs=[]
            for b in ("cnn","linear"):probs.append(np.load(folder/b/"validation_prob.npy"))
            pred=(probs[0]+probs[1]).argmax(1)
            diagnostics(folder,"validation",v_y,pred,v_s)
            rows.append([seed,arm,"validation",len(pred),int((pred==v_y).sum()),float((pred==v_y).mean())])
    seed=PROTOCOL["test_seed"];probabilities={a:[] for a in ARMS}
    for branch in ("cnn","linear"):
        dev="cpu" if branch=="cnn" else "cuda"
        x,y,s=load("test",branch,dev)
        for a in ARMS:
            folder=OUT/"runs"/a/str(seed)/branch
            m=start_model(branch=="cnn",13).to(dev)
            m.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location=dev))
            probs=predict(m,x,s).softmax(1).cpu().numpy()
            probabilities[a].append(probs)
            diagnostics(folder,"test",y.cpu().numpy(),probs.argmax(1),SUBJECTS[s.cpu().numpy()])
    for a,ps in probabilities.items():
        pred=(ps[0]+ps[1]).argmax(1);truth=y.cpu().numpy()
        diagnostics(OUT/"runs"/a/str(seed),"test",truth,pred,SUBJECTS[s.cpu().numpy()])
        rows.append([seed,a,"test",len(y),int((pred==truth).sum()),float((pred==truth).mean())])
    write_csv(OUT/"fusion_results.csv",["seed","training_arm","split","n","correct","accuracy"],rows)
    print(rows,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["cnn","linear","evaluate"])
    stage=ap.parse_args().stage
    if stage=="evaluate":torch.set_num_threads(4);evaluate_pairs()
    else:run(stage)
