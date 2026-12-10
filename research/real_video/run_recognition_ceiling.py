import argparse,time,cv2,torch
import numpy as np
from pathlib import Path
from collections import Counter
from ultralytics import YOLO
import run_scene_graph_tnorm as source
from recognition_ceiling import guided_frame,VIEWS,FLOOR,OPERATING
from support_shards import atomic,digest

def score_clip(det,records,name,has_ids,ref=None):
    raw_curve=[Counter() for _ in source.RAW_GRID];d=Counter();ids=[]
    for key,im,gt,identity in records:
        raw,meta=det.infer(im,source.SIZE);base=raw[raw[:,4]>=OPERATING]
        g,hit=source.matched(gt,base);miss=~hit
        d["raw_tp"]+=int(hit.sum());d["raw_fp"]+=len(base)-int(hit.sum());d["raw_fn"]+=int(miss.sum())
        z,p=guided_frame(im,raw,g[:,2:6],hit,lambda crop,size:det.infer(crop,size)[0]);d.update(z)
        for t,q in zip(source.RAW_GRID,raw_curve):q.update(source.metric(gt,raw[raw[:,4]>=t],meta,False)[0])
        for name2,boxes in p.items():
            for threshold in (FLOOR,OPERATING):
                pp=boxes[boxes[:,4]>=threshold]
                d[name2+"_union_gain_"+str(threshold)]+=source.metric(gt,np.vstack((base,pp)),meta,False)[0]["tp"]-int(hit.sum())
        ids.append(identity)
    if ref is not None:
        assert ids==ref["identity"]
        for q,o in zip(raw_curve,ref["curves"]["raw"]):assert dict(q)=={k:o[k] for k in q}
    assert d["raw_fn"]==d["misses"] and len(ids)==len({v["id"] for v in ids})
    return dict(clip=name,frames=len(ids),identity=ids,identity_sha=digest(ids),raw_curve=raw_curve,diagnostics=d,raw_replay_exact=ref is not None)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["freight","metro"],required=True);p.add_argument("--group",required=True)
    for k in ("reference","plan","weights","root","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2);assert source.sha(a.weights)==source.LARGE_SHA
    model=YOLO(str(a.weights)).model.float().eval()
    for v in model.parameters():v.requires_grad_(False)
    before={n:v.detach().clone() for n,v in model.state_dict().items()};det=source.Detector(model)
    out=dict(status="INCOMPLETE",dataset=a.dataset,group=a.group,weights_sha=source.LARGE_SHA,raw_grid=source.RAW_GRID,scope="GT-guided crop diagnostic only; not deployable metrics",clips=[])
    old=source.score_clip;source.score_clip=score_clip
    try:
        assert a.group in (("7.12",) if a.dataset=="freight" else ("20201120","20201224"))
        (source.freight if a.dataset=="freight" else source.metro)(a,det,out)
    finally:source.score_clip=old
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    out.update(status="COMPLETE_DIAGNOSTIC",frozen_verified=True);atomic(a.output,out)
    d=Counter()
    for c in out["clips"]:d.update(c["diagnostics"])
    print("RECOGNITION_CEILING",a.dataset,a.group,dict(d),flush=True)

if __name__=="__main__":main()
