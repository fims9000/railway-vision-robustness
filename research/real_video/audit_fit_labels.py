"""Training-only audit of suspicious unlabeled people in the exact original fit set.
COCO agreement is NOT ground truth. Never relabel or train from this report.
No source images, coordinates, or unredacted filenames are exported.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from visual import iou

def consensus(raw,large,gt,threshold):
    a=np.asarray(raw,float).reshape(-1,5);b=np.asarray(large,float).reshape(-1,5)
    g=np.asarray(gt,float).reshape(-1,9)[:,2:6]
    a=a[(a[:,4]>=threshold)&(iou(g,a[:,:4]).max(0,initial=0)<.1)]
    b=b[(b[:,4]>=threshold)&(iou(g,b[:,:4]).max(0,initial=0)<.1)]
    s=iou(a[:,:4],b[:,:4]);ok=s>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+s))
    pairs=[(int(k),int(l)) for k,l in zip(i,j) if ok[k,l]]
    return [(a[i,:4],b[j,:4]) for i,j in pairs],len(a),len(b)

def mining_overlap(anchor_boxes,negative,pairs):
    a=np.asarray(anchor_boxes,float).reshape(-1,4)
    q=np.asarray(negative,int)
    if not len(q) or not pairs:return 0,0
    z=a[q]
    left=np.asarray([u for u,v in pairs]);right=np.asarray([v for u,v in pairs])
    hits=(iou(left,z)>=.5)&(iou(right,z)>=.5)
    return int(hits.any(0).sum()),int(hits.any(1).sum())

def merge(a,b):
    for k,v in b.items():a[k]=a.get(k,0)+v

def main():
    import cv2,torch
    from ultralytics import YOLO
    from run_architecture_screen import acquire_fit
    from run_tone_mrsi import make_input
    from run_motion import SHA
    from run_remaining_groups import LARGE_SHA
    from run_support_shard import sha
    from railbench_transfer import ARCH_SHA
    from support_shards import atomic,digest
    from dual_infer import prepare,unpack
    from dense_rank import capture,mining,source_boxes
    p=argparse.ArgumentParser()
    for k in ('reference','weights','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(2)
    a.output.mkdir(parents=True,exist_ok=True)
    ref=json.loads((a.reference/'fit_state.json').read_text())
    assert digest(ref)==ARCH_SHA and ref['status']=='COMPLETE'
    assert sha(a.weights)==SHA and sha('yolov8s.pt')==LARGE_SHA
    fit,manifest=acquire_fit(a.output,2000)
    assert manifest['groups_data']==ref['manifest']['groups_data']
    assert len(fit)==84
    byid={r['id']:g for g,v in manifest['groups_data'].items() for r in v['identity']}
    assert set(byid)=={r['id'] for r in fit}
    base=YOLO(str(a.weights)).model.float().eval()
    larger=YOLO('yolov8s.pt').model.float().eval()
    out=dict(status='INCOMPLETE',reference_sha=ARCH_SHA,base_sha=SHA,larger_sha=LARGE_SHA,fit_manifest_sha=digest(manifest['groups_data']),
        scope='Original training frames only. Agreement flags require independent human inspection; not annotation errors or auto-labels.',
        groups={},totals={},done=[],review_frame_ids=[])
    atomic(a.output/'label_audit.json',out)
    with torch.no_grad():
        for i in range(0,len(fit),4):
            rows=fit[i:i+4]
            X,meta=prepare([r['im'] for r in rows],896)
            raw=unpack(base(X)[0],meta,896);large=unpack(larger(X)[0],meta,896)
            Y,_,train_meta,_=make_input(rows,640);pred,_,_,_=capture(base,Y)
            for j,r in enumerate(rows):
                gt=r['gt'];id=r['id'];g=byid[id]
                mined=mining(pred[j],gt,train_meta[j],id)
                anchors,valid=source_boxes(pred[j],train_meta[j])
                neg=mined['indices'][mined['hard']&~mined['y']]
                assert valid[neg].all()
                ct=dict(frames=1,gt=len(gt),empty_frames=int(not len(gt)),hard_negative_anchors=len(neg))
                flags={}
                for name,t in [('p50',.5),('p75',.75)]:
                    pairs,na,nb=consensus(raw[j],large[j],gt,t)
                    hits,matched=mining_overlap(anchors,neg,pairs)
                    ct.update({name+'_raw_unmatched':na,name+'_larger_unmatched':nb,name+'_agreed_pairs':len(pairs),
                        name+'_flagged_frames':int(bool(pairs)),name+'_flagged_empty_frames':int(bool(pairs) and not len(gt)),
                        name+'_negative_anchor_hits':hits,name+'_pairs_with_negative_hits':matched})
                    if pairs:flags[name]=dict(agreed=len(pairs),negative_anchor_hits=hits)
                if flags:out['review_frame_ids'].append(dict(id=id,group=g,flags=flags))
                merge(out['groups'].setdefault(g,{}),ct);merge(out['totals'],ct);out['done'].append(id)
            atomic(a.output/'label_audit.json',out)
            print('FIT_LABEL_AUDIT',len(out['done']),len(fit),flush=True)
    assert len(out['done'])==len(set(out['done']))==len(fit)
    assert out['totals']['frames']==84 and out['totals']['gt']==sum(len(r['gt']) for r in fit)
    out['status']='COMPLETE';atomic(a.output/'label_audit.json',out)
    print('FIT_LABEL_AUDIT_SUMMARY',json.dumps(out['totals']),flush=True)
if __name__=='__main__':main()
