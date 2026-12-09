"""Audit the augmentation comparison and create shareable report figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"outputs"
REAL="real_resampled"
MIX="real_plus_diffusion"
colors={"validation":"#246786","synthetic":"#bc5926"}


def quality_figure():
    with np.load(OUT/"quality_plot_data.npz") as data:
        fig,axes=plt.subplots(1,3,figsize=(10.5,3),layout="constrained")
        labels={"validation":"Real validation","synthetic":"Diffusion"}
        rng=np.random.default_rng(42)
        for split in ("validation","synthetic"):
            trace=data[f"{split}_traces"][0]
            axes[0].plot(np.arange(500),trace,color=colors[split],linewidth=1.1,label=labels[split])
            cloud=data[f"{split}_pc"]
            ix=rng.choice(len(cloud),450,replace=False)
            axes[1].scatter(cloud[ix,0],cloud[ix,1],s=8,alpha=.24,color=colors[split],rasterized=True)
            freq=np.arange(0,502,2)
            axes[2].plot(freq[1:76],10*np.log10(np.maximum(data[f"{split}_psd"][1:76],1e-12)),
                         color=colors[split],label=labels[split],lw=1.4)
        axes[0].set(xlabel="Time after stimulus (ms)",ylabel="Standardized EEG",title="Oz, subject 02, cat trials")
        axes[0].legend(frameon=False,fontsize=8)
        axes[1].set(xlabel="Training PC 1",ylabel="Training PC 2",title="Training-basis projection")
        axes[2].set(xlabel="Frequency (Hz)",ylabel="PSD (dB re 1 standardized unit²/Hz)",title="Mean across trials and electrodes")
        for ax in axes:ax.spines[["top","right"]].set_visible(False)
        fig.savefig(OUT/"signal_quality.pdf");fig.savefig(OUT/"signal_quality.png",dpi=200);plt.close(fig)


def main():
    with (OUT/"fusion_results.csv").open() as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==8
    q=json.loads((OUT/"quality.json").read_text())
    basis=json.loads((OUT/"basis_info.json").read_text())
    assert np.load(OUT/"synthetic_x.npy",mmap_mode="r").shape==(3900,500,122)
    sy=np.load(OUT/"synthetic_y.npy");ss=np.load(OUT/"synthetic_subjects.npy")
    assert np.all(np.unique(np.column_stack([ss,sy]),axis=0,return_counts=True)[1]==15)
    table=[];by_subject=[]
    def arm_predictions(split,seed,arm):
        d=np.genfromtxt(OUT/f"runs/{arm}/{seed}/{split}_predictions.csv",delimiter=",",names=True,dtype=int)
        assert np.array_equal(d["split_row"],np.arange(5200))
        assert np.array_equal(d["target"],np.load(ROOT/f"cache/{split}_y.npy"))
        assert np.array_equal(d["subject"],np.load(ROOT/f"cache/{split}_subjects.npy"))
        cm=np.zeros((20,20),dtype=int);np.add.at(cm,(d["target"],d["prediction"]),1)
        stored=np.loadtxt(OUT/f"runs/{arm}/{seed}/{split}_confusion_matrix.csv",delimiter=",",dtype=int)
        assert np.array_equal(cm,stored)
        hit=d["target"]==d["prediction"]
        recorded=next(r for r in rows if r["training_arm"]==arm and r["split"]==split and int(r["seed"])==seed)
        assert int(recorded["correct"])==hit.sum() and np.isclose(float(recorded["accuracy"]),hit.mean())
        return hit,d["subject"]
    for split,seeds in [("validation",[42,43,44]),("test",[42])]:
        for seed in seeds:
            a,ids=arm_predictions(split,seed,REAL);b,_=arm_predictions(split,seed,MIX)
            delta=b.astype(int)-a.astype(int)
            row={"split":split,"seed":seed,"real_correct":int(a.sum()),"mixed_correct":int(b.sum()),
                 "real_percent":a.mean()*100,"mixed_percent":b.mean()*100,"delta_pp":100*delta.mean(),
                 "gained":int((delta>0).sum()),"lost":int((delta<0).sum())}
            table.append(row)
            for s in np.unique(ids):
                mask=ids==s
                by_subject.append(dict(split=split,seed=seed,subject=int(s),n=int(mask.sum()),
                                       real_correct=int(a[mask].sum()),mixed_correct=int(b[mask].sum()),delta_pp=100*delta[mask].mean()))
    for name,values in [("paired_comparison.csv",table),("paired_subjects.csv",by_subject)]:
        with (OUT/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    avg={k:float(np.mean([r[k] for r in table[:3]])) for k in ("real_percent","mixed_percent","delta_pp")}
    quality_figure()
    fig,ax=plt.subplots(figsize=(5.4,3.2),layout="constrained")
    for i,r in enumerate(table):
        ax.plot([i-.12,i+.12],[r["real_percent"],r["mixed_percent"]],color="#a6b0b7",lw=2)
        ax.scatter(i-.12,r["real_percent"],color="#246786",label="Real only" if i==0 else None,zorder=3)
        ax.scatter(i+.12,r["mixed_percent"],color="#bc5926",label="Real + diffusion" if i==0 else None,zorder=3)
    ax.set(xticks=range(4),xticklabels=["Val 42","Val 43","Val 44","Test 42"],ylabel="Fusion accuracy (%)",title="Matched training budgets")
    ax.axvline(2.5,ls=":",color="#8a8a8a");ax.legend(frameon=False,ncols=2,fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"augmentation_effect.pdf");plt.close(fig)
    original=json.loads((ROOT/"final_tasks/classification/summary.json").read_text())["equal_fusion"]
    lines=["# Extra credit — diffusion augmentation of MSS EEG","",
        "A conditional latent diffusion model generated 3,900 standardized EEG trials (500 time samples × 122 electrodes). There are 15 trials for each of 13 subjects and 20 categories. Only sessions 01–03 supplied data for fitting the generator, latent basis, normalization and class templates.",
        "", "## Generation","",
        f"The training representation retains 64 temporal cosine coefficients, 48 spatial components and 384 whitened residual PCs. The decoder adds a training-derived subject/class ERP template with a shrunk interaction term. Together these capture {100*basis['captured_training_squared_energy_fraction']:.1f}% of training squared signal energy. A timestep-, subject- and class-conditioned residual MLP predicts Gaussian noise with mean squared error, using 4,000 AdamW updates and an exponential moving average of weights. Generation starts from independent Gaussian noise and uses 100 cosine-schedule reverse DDPM steps. Clean latent estimates are clipped at ±5 whitened units. Synthetic waveforms are in the same train-standardized channel/time coordinates consumed by both classifiers.",
        "", "## Quality","",
        "Quality comparisons use 3,900 trials per group, matched across subject and category. The waveform panel shows independent real and synthetic examples with the same subject, category and electrode. Panels 2 and 3 show training-basis projections and power spectra. All amplitudes are in standardized units.",
        "", "| Quantity | Real training subset | Real validation subset | Synthetic |","|---|---:|---:|---:|"]
    for desc,key,factor in [("Temporal RMS","temporal_rms",1),("Power in 64–100 Hz (% of total)","hz_64_to_100_power_fraction",100),
                            ("Real-trained fusion accuracy (%)","real_trained_fusion_accuracy",100),
                            ("Matched-size ridge probe, evaluated on real validation (%)","probe_train_this_evaluate_real_validation",100),
                            ("Class contrast ERP cosine with real validation","contrast_erp_cosine_with_real_validation",1),
                            ("Spatial covariance relative error to real validation","spatial_covariance_relative_error_to_validation",1),
                            ("Median nearest real training cosine within subject","median_nearest_same_subject_train_cosine",1)]:
        vals=[f"{q[d][key]*factor:.3f}" if key in q[d] else "—" for d in ("train","validation","synthetic")]
        lines.append("| "+desc+" | "+" | ".join(vals)+" |")
    lines+=["","Training PCA and temporal truncation suppress high frequencies. Category conditioning includes explicit training-derived templates, so recognizable synthetic labels alone cannot establish transfer to new real EEG. The ridge probe uses 10 window means per electrode and the same shrinkage rule on real or synthetic training data. Real validation recordings provide the held-out target for both probes.",
       "", "## Downstream classification","",
       "The locked classifier combines the mean-only multiscale CNN and the 10-ms linear decoder by averaging class probabilities. Both branches of both arms were newly initialized and trained for 30 epochs. Each epoch uses 15,600 original real trials plus 3,900 additional slots. The real-only arm fills those slots with matched-subject, matched-class real draws with replacement; the mixed arm fills them with diffusion samples. Batch order and initial parameters match across arms per seed and branch. Checkpoints are chosen per branch on session 04 accuracy with a lower CE tiebreaker. Only the prespecified seed 42 was evaluated on session 05. This session had already been evaluated for the earlier course report before the extra-credit study.",
       "", "| Split | Seed | Real only | Real + synthetic | Change (pp) |","|---|---:|---:|---:|---:|"]
    for r in table:
        lines.append(f"| {r['split']} | {r['seed']} | {r['real_percent']:.2f}% | {r['mixed_percent']:.2f}% | {r['delta_pp']:+.2f} |")
    lines += [f"| Validation mean | 3 seeds | {avg['real_percent']:.2f}% | {avg['mixed_percent']:.2f}% | {avg['delta_pp']:+.2f} |","",
       f"Historical reference: the original seed-42 real-only fusion trained with 15,600 examples per epoch reached {100*original['test']['accuracy']:.2f}% on session 05. The matched real-only arm above controls for the extra optimization budget. Validation seeds reuse one split and share a single generated pool.",
       "", "Methods and references: [Ho et al., DDPM](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html); [Siddhad et al., EEG augmentation for emotion recognition](https://arxiv.org/abs/2401.16878). Here the generation task is single-trial visual category decoding on MSS.",""]
    wins=sum(r["delta_pp"]>0 for r in table[:3])
    ties=sum(r["delta_pp"]==0 for r in table[:3])
    test=table[-1]
    lines+=["## Interpretation","",
        f"The mixed-data classifier had higher validation accuracy in {wins} of three paired seeds ({ties} ties). On the prespecified test seed the paired difference was {test['delta_pp']:+.2f} percentage points ({test['mixed_correct']-test['real_correct']:+d} correct predictions out of 5,200). This characterizes the fixed generator, 20% synthetic exposure and tested classifier. Frequency truncation and lower amplitude reduce the realism of the synthetic trials, and one generator seed and one held-out session limit precision.",
        "", "Artifacts: signal_quality.pdf; augmentation_effect.pdf; paired_comparison.csv; paired_subjects.csv; quality.json. The large synthetic_x.npy with aligned synthetic_y.npy and synthetic_subjects.npy is stored locally. Generation code, denoiser weights and the basis are available alongside the experiment.",""]
    (OUT/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    print("Validation means",avg,"Test",table[-1])

if __name__=="__main__":main()
