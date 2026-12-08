import numpy as np,torch
from ultralytics import YOLO
from dense_rank import *
def test_identity_and_bound():
    torch.set_num_threads(1);m=YOLO('yolov8n.yaml',verbose=False).model.eval()
    p,f,z,_=capture(m,torch.rand(2,3,128,128))
    for mode in MODES:
        q=Correction(mode);out=q.correct(p,f,z)
        torch.testing.assert_close(out,p,rtol=1e-6,atol=1e-7)
        with torch.no_grad():
            for block in q.blocks:block[-1].bias.fill_(10)
            out=q.correct(p,f,z)
        assert torch.equal(out[:,:4],p[:,:4]) and torch.equal(out[:,5:],p[:,5:])
        for l,v in enumerate(f):assert q.residual(l,v).abs().max()<=GAMMA

def test_mining_and_actual_assignment():
    p=torch.zeros(84,4);p[:4,0]=torch.tensor([10,10,20,20]);p[:4,1]=torch.tensor([60,60,20,20]);p[:4,2]=torch.tensor([15,15,20,20]);p[:4,3]=torch.tensor([80,80,10,10]);p[4]=torch.tensor([.1,.9,.4,.8])
    gt=np.array([[0,0,0,0,20,20,1,1,1.]])
    a=mining(p,gt,(0,0,1.,1.,128,128),'x')
    assert a['indices'][a['y']].tolist()==[0] and 2 not in a['indices']
    assert a['gt_with_positive']==1
    m=YOLO('yolov8n.yaml',verbose=False).model.eval();b=[dict(im=np.full((128,128,3),80,np.uint8),gt=gt),dict(im=np.zeros((128,128,3),np.uint8),gt=np.empty((0,9)))]
    X,_,_,t=make_input(b,128);_,_,_,raw=capture(m,X);v=assigned_counts(m,raw,t)
    assert v[0]['gt']==1 and v[1]['gt']==0 and v[1]['assigned_gt']==0

def test_rank_gradient_and_training_reopen():
    z=torch.tensor([-2.,2.]);d=torch.zeros(2,requires_grad=True);y=torch.tensor([1.,0.])
    v,a=objective('visual_rank',z,d,y);v.backward()
    assert d.grad[0]<0 and d.grad[1]>0 and a['rank']>0
    b=[]
    for c in CHANNELS:
        b.append(dict(f=torch.rand(4,c+2),z=torch.tensor([-2.,2.,-3.,3.]),y=torch.tensor([1.,0.,1.,0.]),hard=torch.ones(4,dtype=torch.bool),random=torch.ones(4,dtype=torch.bool)))
    rows=[dict(group='F:1',blocks=b),dict(group='M:1',blocks=b)]
    for mode in MODES:
        m,a=train_correction(mode,rows,epochs=1,batch=2);assert a['steps']==1 and a['parameter_delta_l2']>0
        c=Correction(mode);c.load_state_dict(m.state_dict(),strict=True);torch.testing.assert_close(c.residual(0,b[0]['f']),m.residual(0,b[0]['f']))

def test_fp_types():
    g=np.array([[0,0,0,0,20,20,1,1,1.]])
    p=np.array([[0,0,20,20,.9],[0,0,20,20,.8],[5,5,20,20,.7],[70,70,10,10,.6]])
    assert fp_types(g,p)==dict(tp=1,fp=3,fn=0,duplicate=1,localization=1,background=1)

def test_calibration_rejects_bad_group():
    ss=[]
    for i,g in enumerate(TUNE):
        a={m:np.tile([1,0],(len(GRID),1)) for m in METHODS}
        for m in a:a[m][-1]=[0,0]
        a['visual_rank'][0]=[0 if i==0 else 4,0];a['visual_rank'][1]=[2,0]
        a['visual_focal'][0]=[4,1]
        ss.append(dict(identity=dict(group=g,role='tune',training_sha='x'),status='COMPLETE',raw25=dict(tp=1,fp=0),grid={m:v.tolist() for m,v in a.items()},ids=['a'],done={'a':'scored'}))
    p=calibration(ss,'x');assert p['selected']=='visual_rank' and p['methods']['visual_rank']['threshold']==GRID[1]
