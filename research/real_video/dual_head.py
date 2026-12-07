"""One frozen YOLO backbone, original and domain-adapted detection heads.
No reference labels in shared inference or acceptance logic.
"""
import numpy as np
import torch
from ultralytics.utils.nms import non_max_suppression
from phase import restore
from visual import iou

def verify_backbone(original,adapted):
    a=original.model[:-1].state_dict();b=adapted.model[:-1].state_dict()
    assert a.keys()==b.keys()
    assert all(torch.equal(a[k],b[k]) for k in a),'backbone changed'

@torch.inference_mode()
def shared_forward(original,adapted,X):
    original.eval();adapted.eval()
    saved=[]
    def capture(module,args):
        # Detect mutates its input list. Save the original feature references
        # in a separate tuple before the first head executes.
        saved.append(tuple(args[0]))
    hook=original.model[-1].register_forward_pre_hook(capture)
    try:a=original(X)
    finally:hook.remove()
    assert len(saved)==1
    b=adapted.model[-1](list(saved[0]))
    return a[0] if isinstance(a,tuple) else a,b[0] if isinstance(b,tuple) else b

@torch.inference_mode()
def single_forward(model,X):
    model.eval();p=model(X)
    return p[0] if isinstance(p,tuple) else p

def unpack(p,metas,size):
    # NMS mutates prediction coordinates, so never modify shared outputs.
    rr=non_max_suppression(p.clone(),conf_thres=.01,iou_thres=.6,classes=[0],max_det=300,max_time_img=5.)
    out=[]
    for a,m in zip(rr,metas):
        a=a[:,:5].cpu().numpy().copy();a[:,2:4]-=a[:,:2]
        out.append(restore(a,m,'raw',size))
    assert len(out)==len(metas)
    return out

def accept(primary,secondary,t0,t1):
    """Preserve accepted primary boxes; recover nonduplicate secondary boxes.

    Suppression only uses boxes already accepted by each source, unlike
    pre-union removal of every low-confidence primary proposal.
    """
    a=np.asarray(primary,dtype=float).reshape(-1,5)
    b=np.asarray(secondary,dtype=float).reshape(-1,5)
    a=a[a[:,4]>=t0];b=b[b[:,4]>=t1]
    out=list(a)
    for r in b[np.argsort(-b[:,4],kind='stable')]:
        if iou(r[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<.5:out.append(r)
    return np.asarray(out,dtype=float).reshape(-1,5)
