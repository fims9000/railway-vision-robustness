"""Controlled YOLOv8n feature-adaptation screen. All trainable methods start
from the same COCO checkpoint where layer correspondence permits it.
No modification of upstream Ultralytics source.
"""
import copy,time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT
from tone_adapter import native_loss
from run_tone_mrsi import make_input
from dual_head import unpack,single_forward,shared_forward,verify_backbone,accept
from visual import iou
from phase import restore
from run_dual_head import direct_counts

TRAINED=('head','neck_head','full','adapter_only','adapter_head','p2')
SINGLE=('raw','larger','raw1280',*TRAINED)
PAIRS={'new_shared_head':'head','new_shared_adapter':'adapter_head'}
METHODS=(*SINGLE,*PAIRS,'old_shared')
FIT=('F:7.8','F:7.12','F:7.13','F:8.3','M:20201120','M:20201224','M:20210305')
TUNE=('F:7.19','F:7.24','M:20201106','M:20210115')
TEST=('F:7.11','F:7.28','F:7.31','F:8.6','M:20201112','M:20201113','M:20210226')
STRESS=('IR:20201029','IR:20201106')
TRAIN_SIZE=640
EVAL_SIZE=896
BATCH=4
EPOCHS=4
RANK=16
GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.65,.8,.9,.95,1.01)

class ResidualAdapter(nn.Module):
    """Identity-initialized low-rank spatial residual: F+U DW3x3 SiLU(VF).
    V/U are 1x1 projections, depthwise correction supplies spatial context.
    No normalization or running statistics; zero U gives exact initial identity.
    """
    def __init__(self,c,rank=RANK):
        super().__init__()
        self.down=nn.Conv2d(c,rank,1,bias=False)
        self.spatial=nn.Conv2d(rank,rank,3,padding=1,groups=rank,bias=False)
        self.up=nn.Conv2d(rank,c,1,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return x+self.up(self.spatial(torch.nn.functional.silu(self.down(x))))

def attach_adapters(m,rank=RANK):
    assert not hasattr(m,'rail_adapters')
    detect=m.model[-1]
    channels=[v[0].conv.in_channels for v in detect.cv2]
    assert channels==[64,128,256],channels
    m.add_module('rail_adapters',nn.ModuleList([ResidualAdapter(c,rank) for c in channels]))
    def adapt(_module,args):
        fs=args[0];assert len(fs)==len(m.rail_adapters)
        return ([a(f) for a,f in zip(m.rail_adapters,fs)],)
    detect.register_forward_pre_hook(adapt)
    return sum(p.numel() for p in m.rail_adapters.parameters())

def copy_compatible(dst,src):
    a=dst.state_dict();b=src.state_dict()
    good={k:v for k,v in b.items() if k in a and a[k].shape==v.shape}
    a.update(good);dst.load_state_dict(a,strict=True)
    return sum(v.numel() for v in good.values()),len(good)

def make_p2(base):
    # Explicit graph correspondence, not accidental index-based weight transfer.
    m=YOLO('yolov8n-p2.yaml',verbose=False).model.float().eval()
    assert len(base.model)==23 and len(m.model)==29
    transferred=0;keys=0
    for old,new in [(i,i) for i in range(16)]+[(i,i+6) for i in range(16,22)]:
        n,k=copy_compatible(m.model[new],base.model[old]);transferred+=n;keys+=k
    a,b=base.model[-1],m.model[-1]
    assert list(map(int,a.stride))==[8,16,32] and list(map(int,b.stride))==[4,8,16,32]
    for name in ('cv2','cv3'):
        for i in range(3):
            n,k=copy_compatible(getattr(b,name)[i+1],getattr(a,name)[i]);transferred+=n;keys+=k
    n,k=copy_compatible(b.dfl,a.dfl);transferred+=n;keys+=k
    return m,dict(transferred_state_elements=transferred,transferred_state_keys=keys,new_graph_layers=list(range(16,22)),new_detection_scale=4)

def make_model(base,kind):
    assert kind in TRAINED
    torch.manual_seed(42)
    init={}
    if kind=='p2':m,init=make_p2(base)
    else:m=copy.deepcopy(base).float().eval()
    # Full/neck/head/adapters use frozen BN statistics for a controlled
    # small-batch comparison; all methods use the identical optimizer budget.
    if kind.startswith('adapter'):init['adapter_parameters']=attach_adapters(m)
    m.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    m.eval()
    for p in m.parameters():p.requires_grad_(False)
    if kind in ('full','p2'):
        for name,p in m.named_parameters():
            if not name.endswith('dfl.conv.weight'):p.requires_grad_(True)
    elif kind=='neck_head':
        for mod in m.model[10:]:
            for p in mod.parameters():p.requires_grad_(True)
    elif kind in ('head','adapter_head'):
        for p in m.model[-1].parameters():p.requires_grad_(True)
    if kind.startswith('adapter'):
        for p in m.rail_adapters.parameters():p.requires_grad_(True)
    # DFL projection is a fixed expectation operator.
    for name,p in m.named_parameters():
        if name.endswith('dfl.conv.weight'):p.requires_grad_(False)
    trainable=[n for n,p in m.named_parameters() if p.requires_grad]
    assert trainable
    return m,dict(kind=kind,parameters=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),initialization=init,trainable_names=trainable)

def train_model(base,kind,fit,epochs=EPOCHS,size=TRAIN_SIZE):
    m,meta=make_model(base,kind)
    # Every unchanged parameter/buffer is checked, not just trainable names.
    before={n:v.detach().clone() for n,v in m.state_dict().items()}
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4)
    start=time.monotonic();losses=[];steps=0
    for e in range(epochs):
        order=np.random.default_rng(42+e).permutation(len(fit));vv=[]
        for i in range(0,len(order),BATCH):
            rows=[fit[j] for j in order[i:i+BATCH]]
            X,_,_,targets=make_input(rows,size)
            opt.zero_grad(set_to_none=True)
            loss=native_loss(m,dict(img=X,**targets))
            assert torch.isfinite(loss) and loss.requires_grad
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,10.)
            assert torch.isfinite(norm)
            opt.step();steps+=1;vv.append(float(loss.detach())/len(rows))
        losses.append(float(np.mean(vv)))
        print('ARCH_TRAIN',kind,e+1,losses[-1],flush=True)
    names=set(meta.pop('trainable_names'))
    current=m.state_dict()
    frozen=[k for k in before if k not in names]
    assert all(torch.equal(current[k],before[k]) for k in frozen),'frozen state changed'
    delta=float(sum((current[k]-before[k]).square().sum() for k in names).sqrt())
    assert np.isfinite(delta) and delta>0
    if kind.startswith('adapter'):
        assert any(not torch.equal(current[k],before[k]) for k in names if k.startswith('rail_adapters.'))
    meta.update(losses=losses,parameter_delta_l2=delta,epochs=epochs,steps=steps,seconds=time.monotonic()-start,frozen_state_verified=True)
    return m.eval(),meta

def max_overlap(gt,p,chunk=2048):
    g=gt[:,2:6];v=np.zeros(len(g))
    for k in range(0,len(p),chunk):
        v=np.maximum(v,iou(g,p[k:k+chunk,:4]).max(1,initial=0))
    return v

def dense_diagnostic(pred,gt,p,meta,size):
    # Geometric coverage of dense regression output is a diagnostic upper
    # bound, not a detection count; class 0 is COCO person.
    v=pred.detach().cpu().float().T.numpy()
    assert v.ndim==2 and v.shape[1]==84
    box=v[:,:4].copy()
    # Match the xyxy conversion of Ultralytics NMS before restoring to source.
    lo=box[:,:2]-box[:,2:]/2;hi=box[:,:2]+box[:,2:]/2
    box=np.column_stack((lo,hi-lo));sc=v[:,4]
    geometric=restore(np.column_stack((box,np.ones(len(box)))),meta,'raw',size)
    person=restore(np.column_stack((box,sc)),meta,'raw',size)
    g=max_overlap(gt,geometric);s=max_overlap(gt,person);n=max_overlap(gt,p)
    oracle=int(direct_counts(gt,p)[0]);fixed=int(direct_counts(gt,p[p[:,4]>=.25])[0])
    out=dict(gt=len(gt),dense_geometry_50=int((g>=.5).sum()),dense_geometry_75=int((g>=.75).sum()),
        person_score_floor_50=int((s>=.5).sum()),post_nms_any_50=int((n>=.5).sum()),
        post_nms_oracle_tp=oracle,tp_at_025=fixed,post_nms_proposals=len(p))
    # A height-stratified proposal diagnostic at the actual model input size.
    heights=gt[:,5]*meta[3]
    for name,mask in [('small_h32',heights<32),('medium_h32_96',(heights>=32)&(heights<96)),('large_h96',heights>=96)]:
        out[name+'_gt']=int(mask.sum());out[name+'_covered50']=int(((n>=.5)&mask).sum())
    return out

def threshold_grid(method,raw,p,gt):
    if method=='old_shared':
        a=direct_counts(gt,p);return np.repeat(a[None],len(GRID),axis=0)
    if method in PAIRS:
        return np.asarray([direct_counts(gt,accept(raw,p,.25,t)) for t in GRID],int)
    return np.asarray([direct_counts(gt,p[p[:,4]>=t]) for t in GRID],int)

def fixed_boxes(method,raw,p,t):
    if method=='old_shared':return p
    if method in PAIRS:return accept(raw,p,.25,t)
    return p[p[:,4]>=t]
