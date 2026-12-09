"""Compute semantic metrics for held-out top-1 retrievals with frozen evaluators."""
import argparse
from collections import Counter
import csv
import json
from math import exp,log
import re
import sys
import numpy as np
import torch
from retrieval_data import HERE, OUT, Corpus
from bert_score import BERTScorer


def corpus_bleu(hypotheses,references):
    hits=np.zeros(4);total=np.zeros(4);hl=rl=0
    for pred,true in zip(hypotheses,references):
        p=re.findall(r"\w+|[^\w\s]",pred.lower());r=re.findall(r"\w+|[^\w\s]",true.lower())
        hl+=len(p);rl+=len(r)
        for n in (1,2,3,4):
            pc=Counter(zip(*(p[k:] for k in range(n))))
            rc=Counter(zip(*(r[k:] for k in range(n))))
            hits[n-1]+=sum((pc&rc).values());total[n-1]+=sum(pc.values())
    if min(hits)==0:return 0.
    return float(exp(min(0,1-rl/hl)+np.log(hits/total).mean()))


def main(modes):
    c=Corpus();gallery,_=c.gallery("test")
    bert=BERTScorer(model_type=str(HERE/"model_assets/roberta-base"),num_layers=10,
                    idf=False,device="cuda",batch_size=64,rescale_with_baseline=False,use_fast_tokenizer=True,nthreads=1)
    bert._tokenizer.model_max_length=512
    fixed_text=torch.load(OUT/"text.pt",weights_only=True)["embeddings"]
    has_images=(OUT/"image.pt").exists()
    if has_images:fixed_image=torch.load(OUT/"image.pt",weights_only=True)["embeddings"]
    for mode in modes:
        gallery=np.arange(len(c.text)) if mode.endswith("/all_captions") else c.gallery("test")[0]
        folder=OUT/mode
        rows=np.genfromtxt(folder/"test_top1.csv",names=True,delimiter=",",dtype=int)
        truth,pred,images=[rows[n] for n in ("target_caption","predicted_caption","image_index")]
        assert np.array_equal(truth,c.text_ids[images])
        ref=[c.text[k] for k in truth];hyp=[c.text[k] for k in pred]
        cache=folder/"test_bertscore.npz"
        if cache.exists():
            with np.load(cache) as d:
                assert np.array_equal(d["truth"],truth) and np.array_equal(d["pred"],pred)
                pr,rc,f1=[d[k] for k in ("precision","recall","f1")]
        else:
            pr,rc,f1=[a.numpy() for a in bert.score(hyp,ref)]
            np.savez_compressed(cache,truth=truth,pred=pred,precision=pr,recall=rc,f1=f1)
        assert np.isfinite(f1).all()
        res=dict(queries=len(rows),bertscore_model="roberta-base L10, no IDF, no baseline rescaling",
                 bert_precision=float(pr.mean()),bert_recall=float(rc.mean()),bert_f1=float(f1.mean()),
                 bert_f1_gt_0_7=float((f1>.7).mean()),corpus_bleu4=corpus_bleu(hyp,ref))
        if has_images:
            rng=np.random.default_rng(42)
            wrong=rng.choice(gallery,len(rows))
            while np.any(wrong==truth):
                m=wrong==truth;wrong[m]=rng.choice(gallery,int(m.sum()))
            # Frozen CLIP cosine, rectified and multiplied by 2.5 (Hessel et al.).
            vec=fixed_image[images]
            for name,cap in [("matched",truth),("random_mismatched",wrong),("retrieved",pred)]:
                score=2.5*(vec*fixed_text[cap]).sum(1).clamp_min(0).numpy()
                res["clipscore_"+name]=dict(mean=float(score.mean()),sd=float(score.std()),
                       quantile_05_50_95=np.quantile(score,[.05,.5,.95]).tolist())
                np.save(folder/f"test_clipscore_{name}.npy",score)
        (folder/"test_semantic.json").write_text(json.dumps(res,indent=2))
        print(mode,res,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("modes",nargs="+");args=ap.parse_args()
    torch.set_num_threads(4);main(args.modes)
