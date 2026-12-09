"""Execute the authors' FC/dataset/trainer for the 100 Table-7 session folds.

The published example leaves paths/subject/session blank and has conflicting
active model selectors. This runner fills those choices with the paper's FC and
lowSpeed setting. Reference model, preprocessing and train() are unmodified.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import random
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
COMMIT = 'b8d85cfd22d8922273de4c094b9829aa1252ed8f'


def import_reference(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT/'reference'/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Dataset = import_reference('paper_dataset', 'dataset_iva23.py').Dataset_iva23
Model = import_reference('paper_fc', 'model/model_fc.py').ModelFC
reference_train = import_reference('paper_train', 'train.py').train


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this local reproduction run')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    manifest=json.loads((ROOT/'file_manifest.json').read_text())
    assert manifest['files_verified']==800 and manifest['sessions']==100
    out=ROOT/'runs'/f'seed{args.seed}'
    if out.exists() and not args.resume:
        raise FileExistsError(f'{out} exists. Use --resume only for this same configuration.')
    out.mkdir(parents=True,exist_ok=True)
    config={'author_commit':COMMIT,'model':'author ModelFC(61000,256,20), including Softmax',
            'preprocessing':'author Dataset_iva23 unchanged; separately fitted on train and evaluation sets',
            'loss':'author CrossEntropyLoss on probabilities and one-hot float targets',
            'optimizer':'Adam, defaults, lr=5e-5','epochs':100,'epoch_indices':[0,99],
            'batch_size_train':300,'batch_size_eval':100,'training_shuffle':True,
            'evaluation_order':'test before train, exactly as author main.py',
            'score':'maximum test Accuracy across epoch indices 0..99, per author summarize.py',
            'train_runs':[1,2,3],'evaluation_runs':[4],'subjects':32,'sessions':100,
            'task':'lowSpeed','initialization':'fresh model for each subject/session',
            'seed':args.seed,'seed_policy':'reset all RNGs to seed before each independent session; author seed not published',
            'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version(),
            'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'tf32':False,'deterministic_algorithms':True,
            'reference_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'reference').rglob('*.py')},
            'data_manifest_sha256':hashlib.sha256((ROOT/'file_manifest.json').read_bytes()).hexdigest(),
            'interpretation':'Paper-code replication; original seed, hardware/software and exact manuscript run state unspecified. Not a new independent course test score.'}
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==config,'Resume configuration mismatch'
    write_json(out/'config.json',config)
    # Snapshot of course scores for clarity; never write into the course runs directory.
    write_json(out/'course_result_reference.json',json.loads((ROOT.parent/'runs/summary.json').read_text()))
    table=json.loads((ROOT/'table7.json').read_text())
    targets={(row['subject'],ses):score for row in table['rows'] for ses,score in enumerate(row['sessions'],1)}
    index={}
    for item in manifest['files']:
        if item['path'].endswith('.npy'):
            index[(item['subject'],item['session'],item['run'])]=Path(item['local_path'])
    folds=sorted(set((s,se) for s,se,_ in index))
    assert len(folds)==100 and set(folds)==set(targets)
    all_results=[]
    start=time.monotonic()
    for fold_index,(subject,session) in enumerate(folds,1):
        fold=out/f'sub-{subject:02d}_ses-{session:02d}'
        if (fold/'result.json').exists() and args.resume:
            all_results.append(json.loads((fold/'result.json').read_text()));continue
        fold.mkdir(exist_ok=True)
        seed_all(args.seed)
        train_paths=[index[(subject,session,run)] for run in [1,2,3]]
        eval_paths=[index[(subject,session,4)]]
        trainset=Dataset([str(p) for p in train_paths],[str(p.with_suffix('.json')) for p in train_paths])
        evalset=Dataset([str(p) for p in eval_paths],[str(p.with_suffix('.json')) for p in eval_paths])
        assert len(trainset)==300 and len(evalset)==100
        assert np.isfinite(trainset.eeg_dataset).all() and np.isfinite(evalset.eeg_dataset).all()
        assert trainset.eeg_dataset.shape==(300,500,122)
        assert np.all(np.sum(trainset.label_onehot_dataset,axis=0)==15)
        assert np.all(np.sum(evalset.label_onehot_dataset,axis=0)==5)
        # Match the source's DataLoader construction/order and global RNG behavior.
        trainloader=torch.utils.data.DataLoader(trainset,len(trainset),shuffle=True)
        evalloader=torch.utils.data.DataLoader(evalset,len(evalset),shuffle=False)
        model=Model(500*122,256,20).to(0)
        optimizer=torch.optim.Adam(model.parameters(),lr=5e-5)
        criterion=torch.nn.CrossEntropyLoss()
        # Capture predictions from the existing evaluation forward call. No extra
        # DataLoader iteration is added, since it would consume a new RNG base seed.
        capture={}
        def save_eval_output(module,inputs,output):
            if not module.training:
                capture['predictions']=output.detach().argmax(1).cpu().numpy().copy()
        hook=model.register_forward_hook(save_eval_output)
        best=-1.;best_epoch=None;history=[];best_predictions=None
        fold_start=time.monotonic()
        with (fold/'history.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['epoch','test Loss','test Accuracy','train Loss','train Accuracy'])
            for epoch in range(100):
                eval_loss,eval_acc=reference_train('test',evalloader,model,optimizer,criterion,0)
                assert np.isfinite(eval_loss)
                if eval_acc>best:
                    best=float(eval_acc);best_epoch=epoch;best_predictions=capture['predictions'].copy()
                    torch.save({'state_dict':model.state_dict(),'subject':subject,'session':session,
                                'epoch':epoch,'best_eval_accuracy':best,'seed':args.seed},fold/'best.pt')
                train_loss,train_acc=reference_train('train',trainloader,model,optimizer,criterion,0)
                assert np.isfinite(train_loss)
                row=[epoch,float(eval_loss),float(eval_acc),float(train_loss),float(train_acc)]
                history.append(row);writer.writerow(row)
                if epoch%25==0:f.flush()
        hook.remove()
        y=evalset.label_onehot_dataset.argmax(1)
        assert int((best_predictions==y).sum())==round(best*100)
        with (fold/'best_predictions.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['trial_index','target','prediction'])
            writer.writerows(zip(range(100),y.tolist(),best_predictions.tolist()))
        cm=np.zeros((20,20),dtype=np.int64);np.add.at(cm,(y,best_predictions),1)
        np.savetxt(fold/'confusion_matrix.csv',cm,delimiter=',',fmt='%d')
        result={'subject':subject,'session':session,'seed':args.seed,'paper_accuracy_percent':targets[(subject,session)],
                'reproduced_accuracy_percent':best*100,'difference_percentage_points':best*100-targets[(subject,session)],
                'best_epoch_index':best_epoch,'updates_before_selected_evaluation':best_epoch,'epochs_run':100,
                'last_evaluated_accuracy_percent':history[-1][2]*100,
                'initial_accuracy_percent':history[0][2]*100,'evaluation_trials':100,
                'time_seconds':time.monotonic()-fold_start,'train_files':[str(p) for p in train_paths],
                'evaluation_files':[str(p) for p in eval_paths]}
        write_json(fold/'result.json',result);all_results.append(result)
        write_json(out/'progress.json',{'completed_sessions':len(all_results),'total_sessions':100,'last_result':result})
        print(f'[{fold_index:03d}/100] sub-{subject:02d} ses-{session:02d}: reproduced={best*100:.2f}% paper={targets[(subject,session)]:.2f}% best_epoch={best_epoch} fold={result["time_seconds"]:.1f}s total={time.monotonic()-start:.0f}s',flush=True)
        del model,optimizer,criterion,trainloader,evalloader,trainset,evalset
        torch.cuda.empty_cache()
    comparisons=[{k:r[k] for k in ['subject','session','paper_accuracy_percent','reproduced_accuracy_percent','difference_percentage_points','best_epoch_index','last_evaluated_accuracy_percent']} for r in all_results]
    with (out/'table7_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    course_subjects={2,3,5,9,14,15,17,19,20,23,24,28,29}
    subset=[r for r in all_results if r['subject'] in course_subjects]
    mean=lambda rs,key:float(np.mean([r[key] for r in rs]))
    summary={'sessions_completed':len(all_results),'subjects':32,'seed':args.seed,'epochs_per_session':100,
             'metric':'mean of per-session maximum evaluation accuracy over 100 evaluations',
             'paper_mean_percent':mean(all_results,'paper_accuracy_percent'),
             'reproduced_mean_percent':mean(all_results,'reproduced_accuracy_percent'),
             'mean_difference_percentage_points':mean(all_results,'difference_percentage_points'),
             'mean_absolute_cell_difference_percentage_points':float(np.mean([abs(r['difference_percentage_points']) for r in all_results])),
             'exact_matching_cells':sum(abs(r['difference_percentage_points'])<1e-8 for r in all_results),
             'last_evaluation_mean_percent':mean(all_results,'last_evaluated_accuracy_percent'),
             'course13_subset':{'sessions':len(subset),'paper_mean_percent':mean(subset,'paper_accuracy_percent'),
                                'reproduced_mean_percent':mean(subset,'reproduced_accuracy_percent')},
             'limitations':['Original random seed and training software/hardware were not specified.',
                            'Maximum of repeated evaluations is the author reporting rule, not an untouched test estimate.',
                            'This is Table 7 within-session reproduction only; it does not reproduce Tables 9/10.'],
             'results':all_results}
    write_json(out/'summary.json',summary)
    print('COMPLETE',json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)


if __name__=='__main__':
    main()
