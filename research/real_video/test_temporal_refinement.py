import numpy as np
import torch
import pytest
from temporal_refinement import *

def row(index,boxes,ids=None):
    a=np.asarray(boxes,np.float32).reshape(-1,5)
    f=torch.zeros((len(a),16));f[:,0]=1
    g=np.array([[index,k,*b[:4],1,1,1] for k,b in zip(ids or [],a)],float).reshape(-1,9)
    return dict(index=index,boxes=a,feat=f,meta=(0,0,1.,1.,100,100),targets=target_rows(a,g,(0,0,1.,1.,100,100)))

def test_bank_preserves_proposals_not_decisions():
    dense=np.array([[20,80,40],[20,80,40],[10,10,10],[20,20,20],[.9,.005,.003]])
    raw=np.array([[15,10,10,20,.9]])
    b,s=proposal_bank(dense,raw,(0,0,1.,1.,100,100),(3,))
    assert s['native']==1 and s['extra']==2 and np.allclose(b[0],raw[0])
    rows=[row(0,b)]
    h=RefinementHead(16,'attention')
    with torch.no_grad():h.cls.bias.fill_(-3)
    p=predict(h,rows,0,context_plan(rows,0))
    assert not (p[:,4]>=.4).any()
    with torch.no_grad():h.cls.bias.fill_(3)
    p=predict(h,rows,0,context_plan(rows,0))
    assert (p[:,4]>=.4).sum()>=2

def test_roi_is_actual_interior_context():
    f=torch.zeros(1,4,10,10);f[:,:,3:7,3:7]=1
    b=np.array([[30,30,40,40,.5]])
    q=roi_features([f],b,(0,0,1,1,100,100),100)
    assert q.shape==(1,8) and q.abs().sum()>0

def test_context_no_cross_gap_or_identity_leak():
    a=row(0,[[10,10,20,30,.8]],[7]);b=row(1,[[11,10,20,30,.2],[80,10,10,20,.8]],[7,9]);c=row(4,[[12,10,20,30,.8]],[7])
    r=[a,b,c];p=context_plan(r,1)
    assert set(p[0][p[0]>=0])=={0}
    assert (context_plan(r,2)[0]<0).all()
    s=context_plan(r,1,True)
    assert (s[1][0][s[1][0]>=0]!=0).all()
    before=pack(r,1,[0,1],p)
    b['targets']['ids'][:]=100
    after=pack(r,1,[0,1],context_plan(r,1))
    for k in before:
        if torch.is_tensor(before[k]):assert torch.equal(before[k],after[k])

def test_head_initializes_native_and_trains_both_directions():
    a=row(0,[[10,10,20,30,.2],[70,10,10,20,.9]],[7,8])
    b=row(1,[[11,10,20,30,.1],[80,10,10,20,.95]],[7])
    r=[a,b];p=pack(r,1,[0,1],context_plan(r,1),True)
    assert p['target']['label'].tolist()==[1,0]
    for mode in MODES:
        h=RefinementHead(16,mode);o=h(p)
        assert torch.allclose(o['logit'].sigmoid(),torch.tensor([.1,.95]),atol=1e-6)
        assert (o['delta']==0).all()
        opt=torch.optim.AdamW(h.parameters(),lr=.01)
        for k in range(8):
            opt.zero_grad();loss,_=objective(h(p),p);assert torch.isfinite(loss);loss.backward();opt.step()
        v=h(p)['logit'].sigmoid()
        assert v[0]>.1 and v[1]<.95
        other=RefinementHead(16,mode);other.load_state_dict(h.state_dict())
        assert torch.equal(h(p)['logit'],other(p)['logit'])

def test_ignore_and_no_candidate_are_safe():
    g=np.array([[0,1,10,10,20,30,0,1,1]])
    x=target_rows([[10,10,20,30,.9],[70,70,10,10,.5]],g,(0,0,1,1,100,100))
    assert x['label'].tolist()==[-1,0]
    r=[row(0,[])];h=RefinementHead(16,'minimum')
    assert predict(h,r,0,context_plan(r,0)).shape==(0,5)

def test_tnorm_order_and_zero_reference():
    a,b,c=map(torch.tensor,(.8,.7,.6))
    assert conjunction(a,b,c,'lukasiewicz')==pytest.approx(.1)
    assert conjunction(a,b,c,'product')==pytest.approx(.336)
    assert conjunction(a,b,c,'minimum')==pytest.approx(.6)
    rows=[row(0,[[10,10,20,30,.8]],[7])]
    p=pack(rows,0,[0],context_plan(rows,0))
    for mode in MODES:assert RefinementHead(16,mode)(p)['weights'].sum()==0
