"""Class- and subject-conditional latent DDPM for standardized MSS trials."""
import copy
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"outputs"
CONFIG=json.loads((HERE/"protocol.json").read_text())["generator"]


def dct_basis(n,k,device):
    phase=(torch.arange(n,device=device,dtype=torch.float64)[:,None]+.5)*torch.arange(k,device=device,dtype=torch.float64)*math.pi/n
    b=phase.cos()*math.sqrt(2/n)
    b[:,0]/=math.sqrt(2)
    return b.float()


class Denoiser(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.register_buffer("frequencies",torch.exp(torch.linspace(0,-math.log(10000),64)))
        self.time=nn.Sequential(nn.Linear(128,384),nn.SiLU(),nn.Linear(384,384))
        self.classes=nn.Embedding(20,384)
        self.subjects=nn.Embedding(13,384)
        self.input=nn.Linear(d,384)
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,512),nn.SiLU(),nn.Linear(512,384)) for _ in range(3))
        self.output=nn.Linear(384,d)

    def forward(self,z,t,y,s):
        angle=t[:,None]*self.frequencies
        cond=self.time(torch.cat((angle.sin(),angle.cos()),1))+self.classes(y)+self.subjects(s)
        h=self.input(z)
        for block in self.blocks:
            h=h+block(h+cond)
        return self.output(h)


def make_latents(device):
    raw=np.load(ROOT/"cache/train_x.npy",mmap_mode="r")
    labels=torch.from_numpy(np.load(ROOT/"cache/train_y.npy")).to(device)
    subjects,indices=np.unique(np.load(ROOT/"cache/train_subjects.npy"),return_inverse=True)
    sid=torch.from_numpy(indices).to(device)
    groups=sid*20+labels
    assert len(labels)==15600 and len(subjects)==13 and (groups.bincount()==60).all()
    time_basis=dct_basis(500,64,device)
    temporal=torch.empty(len(raw),64,122,device=device)
    total_energy=0.
    for i in range(0,len(raw),256):
        x=torch.tensor(np.asarray(raw[i:i+256]).reshape(-1,500,122),device=device)
        temporal[i:i+len(x)]=time_basis.T@x
        total_energy+=float(x.square().sum())
    flat=temporal.flatten(0,1)
    _,spatial=torch.linalg.eigh((flat.T@flat)/len(flat))
    spatial=spatial[:,-48:].contiguous()
    z=(temporal@spatial).flatten(1)
    del temporal,flat
    group_means=torch.stack([z[groups==g].mean(0) for g in range(260)]).reshape(13,20,-1)
    main=group_means.mean(1,keepdim=True)+group_means.mean(0,keepdim=True)-group_means.mean((0,1))
    templates=(main+(group_means-main)/3).flatten(0,1)
    residual=z-templates[groups]
    center=residual.mean(0)
    residual-=center
    eig,v=torch.linalg.eigh((residual.T@residual)/len(residual))
    pcs=v[:,-384:].flip(1).contiguous()
    scale=eig[-384:].flip(0).clamp_min(1e-6).sqrt()
    code=(residual@pcs)/scale
    mse=float((residual-(code*scale)@pcs.T).square().sum())
    retained=(float(z.square().sum())-mse)/total_energy
    basis=dict(time_basis=time_basis,spatial=spatial,templates=templates,residual_center=center,pcs=pcs,scale=scale)
    torch.save({k:v.cpu() for k,v in basis.items()},OUT/"basis.pt")
    (OUT/"basis_info.json").write_text(json.dumps({"train_n":len(raw),"captured_training_squared_energy_fraction":retained,"original_subjects":subjects.tolist()},indent=2))
    return code,labels,sid,subjects,basis


def schedule(device):
    n=CONFIG["ddpm_steps"]
    u=torch.arange(n+1,dtype=torch.float64,device=device)/n
    curve=torch.cos((u+.008)/1.008*math.pi/2).square()
    beta=(1-curve[1:]/curve[:-1]).clamp(1e-6,.999).float()
    alpha=1-beta
    return beta,alpha,alpha.cumprod(0)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/"synthetic_subjects.npy").exists():
        raise FileExistsError("Completed synthetic dataset already exists in outputs.")
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(CONFIG["seed"]);torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    code,y,s,subjects,basis=make_latents(device)
    model=Denoiser(code.shape[1]).to(device)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=CONFIG["learning_rate"],weight_decay=1e-4)
    beta,alpha,abar=schedule(device)
    history=[]
    for step in range(1,CONFIG["optimization_steps"]+1):
        idx=torch.randint(len(code),(CONFIG["batch_size"],),device=device)
        t=torch.randint(len(beta),(len(idx),),device=device)
        noise=torch.randn_like(code[idx])
        at=abar[t,None]
        noised=at.sqrt()*code[idx]+(1-at).sqrt()*noise
        loss=F.mse_loss(model(noised,t,y[idx],s[idx]),noise)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),1-CONFIG["ema_decay"])
        history.append(float(loss.detach()))
        if step%500==0:print("DDPM step",step,"mean noise MSE",np.mean(history[-500:]),flush=True)
    np.savetxt(OUT/"diffusion_noise_loss.csv",history,delimiter=",",header="noise_mse",comments="")
    torch.save(ema.state_dict(),OUT/"denoiser_ema.pt")
    group=torch.arange(260,device=device).repeat_interleave(15)
    sy=group%20;ss=group//20
    shape=(len(sy),500,122)
    result=np.lib.format.open_memmap(OUT/"synthetic_x.npy",mode="w+",dtype=np.float32,shape=shape)
    torch.manual_seed(2027)
    with torch.inference_mode():
        for i in range(0,len(group),192):
            g=group[i:i+192];z=torch.randn(len(g),code.shape[1],device=device)
            for j in range(len(beta)-1,-1,-1):
                t=torch.full((len(g),),j,device=device,dtype=torch.long)
                eps=ema(z,t,sy[i:i+len(g)],ss[i:i+len(g)])
                # Estimate clean coefficients, then sample the exact DDPM posterior.
                x0=((z-(1-abar[j]).sqrt()*eps)/abar[j].sqrt()).clamp(-5,5)
                prev=abar[j-1] if j else torch.ones_like(abar[j])
                z=prev.sqrt()*beta[j]/(1-abar[j])*x0+alpha[j].sqrt()*(1-prev)/(1-abar[j])*z
                if j:z=z+(beta[j]*(1-prev)/(1-abar[j])).sqrt()*torch.randn_like(z)
            coeff=(z*basis["scale"])@basis["pcs"].T+basis["residual_center"]+basis["templates"][g]
            decoded=basis["time_basis"]@(coeff.reshape(-1,64,48)@basis["spatial"].T)
            assert torch.isfinite(decoded).all()
            result[i:i+len(g)]=decoded.cpu().numpy()
    result.flush()
    np.save(OUT/"synthetic_y.npy",sy.cpu().numpy());np.save(OUT/"synthetic_subjects.npy",subjects[ss.cpu().numpy()])
    print("Generated",shape,flush=True)

if __name__=="__main__":main()
