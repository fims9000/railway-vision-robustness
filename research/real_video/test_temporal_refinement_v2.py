import numpy as np
import torch
from temporal_refinement import pack
from temporal_refinement_v2 import *

def row(boxes,gt,native):
    boxes=np.asarray(boxes,np.float32).reshape(-1,5)
    return dict(index=0,boxes=boxes,feat=torch.randn(len(boxes),16),
        meta=(0,0,1.,1.,100,100),gt=np.asarray(gt,float).reshape(-1,9),
        stats=dict(native=native))

def test_competing_duplicate_candidates_and_ignore():
    r=row([[10,10,20,30,.8],[11,10,20,30,.6],[70,10,10,20,.8],[40,40,20,20,.9]],
        [[0,7,10,10,20,30,1,1,1],[0,8,40,40,20,20,0,2,1]],1)
    t=supervision(r)
    assert t['decision'].tolist()==[1,0,0,0]
    assert t['decision_valid'].tolist()==[True,True,True,False]
    assert t['preserve_positive'].tolist()==[True,False,False,False]
    assert t['ids'][:2].tolist()==[7,7]

def test_one_to_one_cardinality_and_empty_frame():
    r=row([[10,10,20,30,.8],[60,10,20,30,.8],[11,10,20,30,.5]],
        [[0,7,10,10,20,30,1,1,1],[0,8,60,10,20,30,1,1,1]],2)
    assert supervision(r)['decision'].sum()==2
    r['gt']=np.empty((0,9));t=supervision(r)
    assert t['decision'].sum()==0 and t['decision_valid'].all()

def test_identity_and_bounded_suppression_with_natural_loss():
    torch.manual_seed(42)
    r=row([[10,10,20,30,.8],[70,10,10,20,.8],[50,70,10,20,.005]],
        [[0,7,10,10,20,30,1,1,1]],2)
    r['targets']=supervision(r);p=pack([r],0,[0,1,2],no_context(r,0),True)
    h=ConservativeHead(16,'attention');o=h(p)
    torch.testing.assert_close(o['logit'].sigmoid(),torch.tensor([.8,.8,.005]),atol=1e-6,rtol=0)
    assert not p['mask'].any() and not p['assoc_mask'].any()
    assert not o['delta'].any()
    opt=torch.optim.AdamW(h.parameters(),lr=.01)
    for i in range(20):
        opt.zero_grad();loss,_=objective(h(p),p);assert torch.isfinite(loss);loss.backward();opt.step()
    o=h(p);assert o['logit'][1]<o['base_logit'][1]
    assert (o['logit']-o['base_logit']).abs().max()<=MAX_RESIDUAL+1e-6
    assert (o['delta']==0).all()

def test_background_only_has_gradient_and_quality_not_added_to_logit():
    r=row([[10,10,20,30,.9],[70,10,10,20,.8]],[],2);r['targets']=supervision(r)
    p=pack([r],0,[0,1],no_context(r,0),True);h=ConservativeHead(16,'product')
    o=h(p);loss,_=objective(o,p);loss.backward()
    assert h.cls.bias.grad.item()>0
    with torch.no_grad():h.quality.bias.fill_(100)
    assert torch.equal(h(p)['logit'],o['logit'])
    assert h.reg.weight.grad is None

def test_checkpoint_selection_penalizes_tp_loss_before_fp_gain():
    a={'a':{'raw':{'tp':5,'fp':5},'head':{'tp':4,'fp':0}}}
    b={'a':{'raw':{'tp':5,'fp':5},'head':{'tp':5,'fp':4}}}
    assert validation_key(b,2)<validation_key(a,4)
