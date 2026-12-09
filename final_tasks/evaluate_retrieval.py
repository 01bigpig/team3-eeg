"""Exact ranking over distinct official captions in a session split."""
import argparse
import csv
import json
from math import prod,log,exp
from collections import Counter
import re
import numpy as np
import torch
from retrieval_data import OUT, Corpus, ROOT
from train_retrieval import Retrieval, load, encode_eeg


def rank(q,text,truth,labels,member):
    """Indices in truth refer to the unique gallery; ties follow canonical text ID."""
    allmetrics=[];tops=[]
    for start in range(0,len(q),128):
        stop=min(start+128,len(q))
        score=(q[start:stop] @ text.T).cpu().numpy()
        order=np.argsort(-score,axis=1,kind="stable")
        exact=order==truth[start:stop,None]
        cls=member[labels[start:stop,None],order]
        assert np.all(exact.sum(1)==1) and np.all(cls.sum(1)>0)
        reciprocal=1/(exact.argmax(1)+1)
        ap=(np.cumsum(cls,axis=1)*cls/np.arange(1,order.shape[1]+1)).sum(1)/cls.sum(1)
        allmetrics.append(np.column_stack([*(exact[:,:k].any(1) for k in (1,3,5)),*(cls[:,:k].any(1) for k in (1,3,5)),reciprocal,ap]))
        tops.extend(order[:,0].tolist())
    return np.vstack(allmetrics),np.array(tops)


def run(split,modes,whole_gallery=False):
    c=Corpus();bundle=torch.load(OUT/"text.pt",weights_only=True)
    caps,member=c.gallery(split)
    if whole_gallery:
        caps=np.arange(len(c.text))
        member=np.zeros((20,len(caps)),dtype=bool)
        member[c.classes,c.text_ids]=True
    images=c.records[split];seen=np.unique(c.records["train"])
    names=["instance_R1","instance_R3","instance_R5","class_R1","class_R3","class_R5","caption_MAP","class_MAP"]
    if any(m!="image_clip" for m in modes):
        x,_,subjects=load(split)
        ids=torch.from_numpy(np.searchsorted(np.unique(np.load(ROOT/"cache/train_subjects.npy")),subjects))
    for mode in modes:
        folder=OUT/mode
        if whole_gallery:folder=folder/"all_captions"
        folder.mkdir(exist_ok=True,parents=True)
        if mode=="image_clip":
            ix=np.unique(images)
            q=torch.load(OUT/"image.pt",weights_only=True)["embeddings"][ix]
            gallery=bundle["embeddings"][caps]
        else:
            ix=images
            model=Retrieval(mode,bundle["projection"]).eval()
            model.load_state_dict(torch.load(OUT/mode/"best.pt",weights_only=True,map_location="cpu"))
            with torch.inference_mode():
                q=encode_eeg(model,x,ids)
                gallery=model.text(bundle["hidden"][caps])
        assert torch.isfinite(q).all() and torch.allclose(q.norm(dim=1),torch.ones(len(q)),atol=2e-5)
        target=np.searchsorted(caps,c.text_ids[ix])
        values,top=rank(q,gallery,target,c.classes[ix],member)
        def mean(v):return {k:float(s) for k,s in zip(names,v.mean(0))}
        unseen=~np.isin(ix,seen)
        info=dict(split=split,queries=len(q),unique_images=len(np.unique(ix)),gallery=len(caps),metrics=mean(values),
                  per_class={str(int(v)):dict(n=int((c.classes[ix]==v).sum()),**mean(values[c.classes[ix]==v])) for v in np.unique(c.classes[ix])})
        if mode!="image_clip":
            info["per_subject"]={str(int(v)):dict(n=int((subjects==v).sum()),**mean(values[subjects==v])) for v in np.unique(subjects)}
        if unseen.any():info["images_absent_from_training"]=dict(n=int(unseen.sum()),**mean(values[unseen]))
        info["chance_exact_R5"]=5/len(caps)
        info["chance_class_R5"]=float(np.mean([1-prod(max(0,len(caps)-int(member[g].sum())-j)/(len(caps)-j) for j in range(5)) for g in c.classes[ix]]))
        (folder/f"{split}_ranking.json").write_text(json.dumps(info,indent=2))
        with (folder/f"{split}_top1.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["query_row","image_index","target_caption","predicted_caption","target_class"])
            w.writerows(zip(range(len(q)),ix,c.text_ids[ix],caps[top],c.classes[ix]))
        print(mode,split,info["metrics"],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("modes",nargs="+",choices=["frozen","partial","lora","image_clip"])
    ap.add_argument("--whole-gallery",action="store_true",help="Evaluate test queries against all distinct descriptions in the course release.")
    args=ap.parse_args();torch.set_num_threads(4)
    for split in (["test"] if args.whole_gallery else ["train","validation","test"]):run(split,args.modes,args.whole_gallery)
