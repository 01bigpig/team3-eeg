"""Predeclared train/validation-only preliminary comparison for the midterm."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time
import numpy as np
import torch
from torch import nn
from model import TemporalSpatialClassifier,check_model
from coordinates import load_coordinates

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from train_baseline import load_split,diagnostics

SUBJECTS=[2,3,5,9,14,15,17,19,20,23,24,28,29]
VARIANTS=['cnn','attention','position_attention']


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def subject_tensor(split,device):
    ids=np.load(ROOT.parent/f'cache/{split}_subjects.npy')
    return torch.tensor([SUBJECTS.index(int(v)) for v in ids],device=device)


@torch.no_grad()
def evaluate(model,x,y,subjects,batch_size=128,predictions=False):
    model.eval();total_loss=0.;correct=0;pred=[]
    for start in range(0,len(y),batch_size):
        z=model(x[start:start+batch_size],subjects[start:start+batch_size])
        target=y[start:start+batch_size]
        total_loss+=nn.functional.cross_entropy(z,target,reduction='sum').item()
        guess=z.argmax(1);correct+=(guess==target).sum().item()
        if predictions:pred.extend(guess.cpu().tolist())
    result={'loss':total_loss/len(y),'accuracy':correct/len(y),'correct':correct,'n':len(y)}
    return (result,np.array(pred)) if predictions else result


def run_one(variant,args,coordinates,train,val,subjects,val_subjects):
    output=ROOT/'runs'/f'{variant}_seed{args.seed}'
    output.mkdir(parents=True,exist_ok=False)
    seed_all(args.seed)
    model=TemporalSpatialClassifier(coordinates,variant=variant).cuda()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=1e-3)
    config={'variant':variant,'seed':args.seed,'learning_rate':args.lr,'optimizer':'AdamW','weight_decay':1e-3,
            'batch_size':args.batch_size,'max_epochs':args.epochs,'patience':args.patience,'dropout':.25,
            'dim':32,'temporal_tokens':10,'temporal_stride_ms':50,'temporal_receptive_field_ms':195,
            'heads':4,'subject_specific_classifiers':13,'total_parameters':sum(p.numel() for p in model.parameters()),
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'data_protocol':'course13 lowSpeed; ses01-03 train / ses04 validation; test not accessed',
            'preprocessing':'exact existing FC course train-only normalization cache',
            'split_sha256':hashlib.sha256((ROOT.parent/'split_manifest.csv').read_bytes()).hexdigest(),
            'normalization_sha256':hashlib.sha256((ROOT.parent/'cache/normalization.npz').read_bytes()).hexdigest(),
            'coordinates_sha256':hashlib.sha256(coordinates.tobytes()).hexdigest(),
            'torch':str(torch.__version__),'python':platform.python_version(),'device':torch.cuda.get_device_name(),
            'precision':'float32; TF32 disabled for matmul/convolution','selection':'validation accuracy, lower loss breaks ties'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    x,y=train;vx,vy=val;best=None;best_epoch=0;started=time.monotonic()
    fields=['epoch','train_loss','train_accuracy','validation_loss','validation_accuracy','elapsed_seconds']
    with (output/'history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for epoch in range(1,args.epochs+1):
            model.train();order=torch.randperm(len(y),device='cuda');loss_sum=0.;correct=0
            for indices in order.split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                logits=model(x[indices],subjects[indices])
                loss=nn.functional.cross_entropy(logits,y[indices])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                loss_sum+=loss.item()*len(indices);correct+=(logits.detach().argmax(1)==y[indices]).sum().item()
            metrics=evaluate(model,vx,vy,val_subjects,args.batch_size)
            row=dict(zip(fields,[epoch,loss_sum/len(y),correct/len(y),metrics['loss'],metrics['accuracy'],time.monotonic()-started]))
            writer.writerow(row);f.flush()
            key=(metrics['accuracy'],-metrics['loss'])
            if best is None or key>best:
                best=key;best_epoch=epoch
                torch.save({'state_dict':model.state_dict(),'config':config,'epoch':epoch,'validation':metrics},output/'best.pt')
            print(f'{variant} epoch={epoch:02d} train={100*row["train_accuracy"]:.2f}% val={100*metrics["accuracy"]:.2f}% CE={metrics["loss"]:.4f} best={best_epoch} elapsed={row["elapsed_seconds"]:.0f}s',flush=True)
            if epoch-best_epoch>=args.patience:break
    checkpoint=torch.load(output/'best.pt',weights_only=True,map_location='cuda');model.load_state_dict(checkpoint['state_dict'])
    metrics,pred=evaluate(model,vx,vy,val_subjects,args.batch_size,predictions=True)
    diagnostics(output,'validation',vy.cpu().numpy(),pred,np.load(ROOT.parent/'cache/validation_subjects.npy'))
    result={'variant':variant,'best_epoch':best_epoch,'epochs_run':epoch,'validation':metrics,
            'trainable_parameters':config['trainable_parameters'],'time_seconds':time.monotonic()-started}
    (output/'result.json').write_text(json.dumps(result,indent=2))
    del model,optimizer,checkpoint;torch.cuda.empty_cache()
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--patience',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=128);ap.add_argument('--lr',type=float,default=5e-4);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--check-only',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False
    coordinates=load_coordinates()
    check=check_model(coordinates);(ROOT/'model_checks.json').write_text(json.dumps(check,indent=2));print('Model checks passed',check,flush=True)
    if args.check_only:return
    out=ROOT/'runs';out.mkdir(exist_ok=True)
    print('Loading existing train/validation cache; test remains outside this experiment.',flush=True)
    train=load_split('train','cuda');val=load_split('validation','cuda')
    subjects=subject_tensor('train','cuda');val_subjects=subject_tensor('validation','cuda')
    results=[]
    for variant in VARIANTS:
        result=run_one(variant,args,coordinates,train,val,subjects,val_subjects);results.append(result)
        (out/'progress.json').write_text(json.dumps(results,indent=2))
    summary={'purpose':'preliminary validation comparison; single seed',
             'runs':results,'test_evaluations_this_experiment':0,
             'coordinate_prior':'shared cap geometry; no visual-region hard selection'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':main()
