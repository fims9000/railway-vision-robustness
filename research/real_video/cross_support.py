"""Cross-head support scores. Original accepted boxes are never removed.
Confidence outputs are scores, not calibrated posterior probabilities.
"""
import numpy as np
from visual import iou

MODES=('independent','agreement','bonus')
GRID=(.01,.025,.05,.1,.15,.25,.4,.6,.8,.9,1.01)

def supported(a,b,mode):
    a=np.asarray(a,float).reshape(-1,5).copy()
    b=np.asarray(b,float).reshape(-1,5)
    assert mode in MODES
    if mode=='independent' or not len(a):return a
    # Match evidence only from overlapping predictions, not GT or positions alone.
    support=(iou(a[:,:4],b[:,:4])**2*b[None,:,4]).max(axis=1,initial=0)
    s=a[:,4]
    if mode=='agreement':a[:,4]=s*(.5+.5*support)
    else:a[:,4]=s+.5*(1-s)*support
    return a

def prepare(raw,head,mode):
    raw=np.asarray(raw,float).reshape(-1,5)
    head=np.asarray(head,float).reshape(-1,5)
    base=raw[raw[:,4]>=.25]
    weak=raw[raw[:,4]<.25]
    return base,supported(weak,head,mode),supported(head,raw,mode)

def gate(prepared,t0,t1):
    base,a,b=prepared
    # Source-specific thresholds, common descending score order, then
    # deduplication against already accepted boxes. Ties use fixed order.
    cand=np.concatenate((a[a[:,4]>=t0],b[b[:,4]>=t1]),axis=0)
    out=list(base)
    for r in cand[np.argsort(-cand[:,4],kind='stable')]:
        if iou(r[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<.5:out.append(r)
    return np.asarray(out,float).reshape(-1,5)
