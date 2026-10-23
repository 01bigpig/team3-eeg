"""Matched 12-epoch pilot: ten vs fifty temporal tokens, no test-set access."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch import nn
from model import ResolutionClassifier,verify_resolution

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT))
from train_baseline import load_split,diagnostics
from spatial_temporal.coordinates import load_coordinates
SUBJECTS=[2,3,5,9,14,15,17,19,20,23,24,28,29]


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def load_subjects(split):
    return torch.tensor([SUBJECTS.index(int(v)) for v in np.load(PROJECT/f'cache/{split}_subjects.npy')],device='cuda')


@torch.no_grad()
def evaluate(model,x,y,subjects,predictions=False):
    model.eval();loss=0.;correct=0;pred=[]
    for i in range(0,len(y),128):
        z=model(x[i:i+128],subjects[i:i+128]);target=y[i:i+128]
        loss+=nn.functional.cross_entropy(z,target,reduction='sum').item()
        guess=z.argmax(1);correct+=(guess==target).sum().item()
        if predictions:pred.extend(guess.cpu().tolist())
    result={'loss':loss/len(y),'accuracy':correct/len(y),'correct':correct,'n':len(y)}
    return (result,np.array(pred)) if predictions else result


def train_one(resolution,coords,train,validation,subjects,vsubjects):
    out=ROOT/'runs'/f'{resolution}_seed42';out.mkdir(parents=True,exist_ok=False)
    seed_all(42);model=ResolutionClassifier(coords,resolution).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-3)
    x,y=train;vx,vy=validation
    config={'resolution':resolution,'temporal_tokens':model.tokens,'token_stride_ms':model.token_stride,
            'convolution_strides':[5,5,2] if resolution=='coarse10' else [5,1,2],
            'convolution_dilations':[1,1,1] if resolution=='coarse10' else [1,1,5],
            'post_pool_temporal_conv_dilation':1 if resolution=='coarse10' else 5,
            'cnn_receptive_field_ms':195,'post_pool_time_conv_receptive_field_ms':295,
            'time_position_parameters':'same 10 anchors; fine model interpolates by physical time, clamps after 450 ms',
            'parameter_count':sum(p.numel() for p in model.parameters()),'seed':42,'epochs':12,'early_stopping':False,
            'optimizer':'AdamW','learning_rate':5e-4,'weight_decay':1e-3,'batch_size':128,'clip_grad_norm':1.0,
            'data_order':'independent CUDA generator seed 1042+epoch; identical across arms',
            'selection':'validation accuracy, lower validation CE tiebreak','precision':'float32, TF32 disabled',
            'attention_checkpointing':resolution=='fine50','attention_chunk':1280,'torch':str(torch.__version__),
            'gpu':torch.cuda.get_device_name(0),'train_trials':len(y),'validation_trials':len(vy),'test_accessed':False,
            'split_sha256':hashlib.sha256((PROJECT/'split_manifest.csv').read_bytes()).hexdigest(),
            'normalization_sha256':hashlib.sha256((PROJECT/'cache/normalization.npz').read_bytes()).hexdigest()}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    best=None;best_epoch=0;orders=[];start=time.monotonic();epoch_durations=[]
    torch.cuda.reset_peak_memory_stats()
    fields=['epoch','train_loss','train_accuracy','validation_loss','validation_accuracy','epoch_seconds','elapsed_seconds']
    with (out/'history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for epoch in range(1,13):
            epoch_start=time.monotonic();model.train()
            g=torch.Generator(device='cuda');g.manual_seed(1042+epoch)
            order=torch.randperm(len(y),device='cuda',generator=g)
            orders.append(hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest())
            total=0.;correct=0
            for idx in order.split(128):
                optimizer.zero_grad(set_to_none=True);z=model(x[idx],subjects[idx]);loss=nn.functional.cross_entropy(z,y[idx])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                total+=loss.item()*len(idx);correct+=(z.detach().argmax(1)==y[idx]).sum().item()
            val=evaluate(model,vx,vy,vsubjects)
            elapsed=time.monotonic()-epoch_start;epoch_durations.append(elapsed)
            writer.writerow(dict(zip(fields,[epoch,total/len(y),correct/len(y),val['loss'],val['accuracy'],elapsed,time.monotonic()-start])));f.flush()
            key=(val['accuracy'],-val['loss'])
            if best is None or key>best:
                best=key;best_epoch=epoch
                torch.save({'state_dict':model.state_dict(),'config':config,'epoch':epoch,'validation':val},out/'best.pt')
            print(f'{resolution} epoch={epoch:02d}/12 train={100*correct/len(y):.2f}% val={100*val["accuracy"]:.2f}% CE={val["loss"]:.4f} epoch_s={elapsed:.1f} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}',flush=True)
    peak=torch.cuda.max_memory_allocated()/2**30
    ckpt=torch.load(out/'best.pt',map_location='cuda',weights_only=True);model.load_state_dict(ckpt['state_dict'])
    val,pred=evaluate(model,vx,vy,vsubjects,predictions=True)
    diagnostics(out,'validation',vy.cpu().numpy(),pred,np.load(PROJECT/'cache/validation_subjects.npy'))
    (out/'batch_order_hashes.json').write_text(json.dumps(orders,indent=2))
    result={'resolution':resolution,'tokens':model.tokens,'best_epoch':best_epoch,'epochs_run':12,'validation':val,
            'parameter_count':config['parameter_count'],'duration_seconds':time.monotonic()-start,
            'median_epoch_seconds_excluding_first':float(np.median(epoch_durations[1:])),
            'peak_torch_allocated_gib_including_data':peak}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    del model,optimizer,ckpt;torch.cuda.empty_cache()
    return result


def main():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False
    coords=load_coordinates()
    checks=verify_resolution(coords);(ROOT/'model_checks.json').write_text(json.dumps(checks,indent=2));print('CHECKS',checks,flush=True)
    torch.cuda.empty_cache()
    if '--check-only' in sys.argv:return
    train=load_split('train','cuda');validation=load_split('validation','cuda')
    subjects=load_subjects('train');vsubjects=load_subjects('validation')
    results=[]
    for resolution in ['coarse10','fine50']:
        results.append(train_one(resolution,coords,train,validation,subjects,vsubjects))
        (ROOT/'runs/progress.json').write_text(json.dumps(results,indent=2))
    a=json.loads((ROOT/'runs/coarse10_seed42/batch_order_hashes.json').read_text())
    b=json.loads((ROOT/'runs/fine50_seed42/batch_order_hashes.json').read_text());assert a==b
    summary={'purpose':'12-epoch paired pilot, single seed, validation only','results':results,
             'difference_percentage_points':100*(results[1]['validation']['accuracy']-results[0]['validation']['accuracy']),
             'same_batch_order_verified':True,'test_evaluations':0,
             'caveats':['Short fixed training budget and one seed; not a robust superiority claim.',
                        'Fine model uses denser sampling, compensating dilation, and interpolated time embeddings.',
                        'Dropout realizations differ because tensor shapes differ; checkpointing preserves each realization.',
                        '12-epoch control uses independent batch-order RNG and is a new control, not the historical 5.04% run.']}
    (ROOT/'runs/summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':main()
