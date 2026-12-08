import numpy as np,torch,pytest
from ultralytics import YOLO
from architecture_screen import *
from architecture_aggregate import choose

def test_adapter_identity_and_budget():
    torch.set_num_threads(1)
    a=ResidualAdapter(64);x=torch.randn(1,64,16,16)
    assert torch.equal(a(x),x)
    a(x).square().mean().backward()
    assert a.up.weight.grad.abs().sum()>0
    assert sum(p.numel() for p in a.parameters())==2*64*16+16*9

def test_architectures_train_and_reopen():
    torch.set_num_threads(1)
    base=YOLO('yolov8n.yaml',verbose=False).model.float().eval()
    fit=[dict(im=np.full((128,128,3),80,np.uint8),gt=np.array([[0,0,25,25,55,72,1,1,1.]])),
         dict(im=np.full((128,128,3),100,np.uint8),gt=np.empty((0,9)))]
    X=torch.rand(1,3,128,128)
    orig=single_forward(base,X)
    for kind in TRAINED:
        m,meta=make_model(base,kind)
        if kind!='p2':torch.testing.assert_close(single_forward(m,X),orig,rtol=1e-5,atol=1e-5)
        if kind.startswith('adapter'):assert meta['initialization']['adapter_parameters']==14768
        if kind=='p2':
            assert list(map(int,m.model[-1].stride))==[4,8,16,32]
            assert meta['initialization']['transferred_state_keys']>0
        del m
        m,meta=train_model(base,kind,fit,epochs=1,size=128)
        assert meta['steps']==1 and meta['frozen_state_verified']
        c,_=make_model(base,kind);c.load_state_dict(m.state_dict(),strict=True)
        torch.testing.assert_close(single_forward(c,X),single_forward(m,X),rtol=1e-5,atol=1e-5)
        if kind in ('head','adapter_head'):
            verify_backbone(base,m)
            a,b=shared_forward(base,m,X)
            torch.testing.assert_close(a,orig,rtol=1e-5,atol=1e-5)
            torch.testing.assert_close(b,single_forward(m,X),rtol=1e-5,atol=1e-5)

def test_dense_error_diagnostic():
    gt=np.array([[0,0,0,0,20,20,1,1,1],[0,0,50,50,20,20,1,1,1.]])
    z=torch.zeros(84,2);z[:4,0]=torch.tensor([10,10,20,20]);z[:4,1]=torch.tensor([60,60,20,20]);z[4]=torch.tensor([.8,.001])
    p=np.array([[0,0,20,20,.8]])
    v=dense_diagnostic(z,gt,p,(0,0,1.,1.,128,128),128)
    assert v['dense_geometry_50']==2 and v['person_score_floor_50']==1 and v['post_nms_oracle_tp']==1
    assert v['small_h32_gt']==2 and v['small_h32_covered50']==1

def test_calibration_prefers_feasible_groupwise_point():
    sh=[]
    for i,g in enumerate(TUNE):
        a={m:np.tile([1,0],(len(GRID),1)) for m in METHODS}
        for m in a:a[m][-1]=[0,0]
        a['adapter_head'][1]=[0 if i==0 else 4,0]
        a['adapter_head'][2]=[2,0]
        a['full'][1]=[4,1]
        sh.append(dict(identity=dict(group=g,stage='tune',training_sha='x'),status='COMPLETE',ids=['a'],done={'a':'scored'},gt=4,raw25=dict(tp=1,fp=0),grid={m:v.tolist() for m,v in a.items()}))
    c=choose(sh,'x')
    assert c['selected']=='adapter_head' and c['methods']['adapter_head']['threshold']==GRID[2]

def test_grid_keeps_base_for_pair():
    raw=np.array([[0,0,20,20,.8]])
    p=np.array([[30,30,20,20,.8]])
    gt=np.array([[0,0,0,0,20,20,1,1,1],[0,0,30,30,20,20,1,1,1.]])
    g=threshold_grid('new_shared_adapter',raw,p,gt)
    assert list(g[0])==[2,0] and list(g[-1])==[1,0]
