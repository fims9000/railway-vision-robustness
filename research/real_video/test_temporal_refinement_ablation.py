import numpy as np
import torch
from temporal_refinement import RefinementHead,context_plan,pack
from temporal_refinement_ablation import ablation_boxes,score_values,VARIANTS

def test_all_component_ablations_return_finite_real_boxes():
    boxes=np.array([[10,10,20,30,.9],[60,10,20,30,.8]],float)
    gt=np.array([[0,1,10,10,20,30,1,1,1]],float)
    feat=torch.zeros((2,16));feat[:,0]=1
    row=dict(index=0,boxes=boxes,feat=feat,meta=(0,0,1.,1.,100,100),gt=gt)
    rows=[row];p=pack(rows,0,[0,1],context_plan(rows,0,True));h=RefinementHead(16,'spatial')
    with torch.no_grad():o=h(p)
    assert len(VARIANTS)==8
    for v in VARIANTS:
        q=ablation_boxes(row,o,v)
        assert q.ndim==2 and q.shape[1]==5 and np.isfinite(q).all()

def test_score_values_separate_positive_background_and_ignore():
    boxes=np.array([[10,10,20,30,.9],[60,10,20,30,.8],[5,5,50,50,.2]],float)
    gt=np.array([[0,1,10,10,20,30,1,1,1],[0,2,5,5,50,50,0,1,1]],float)
    feat=torch.zeros((3,16));feat[:,0]=1
    row=dict(index=0,boxes=boxes,feat=feat,meta=(0,0,1.,1.,100,100),gt=gt)
    rows=[row];p=pack(rows,0,[0,1,2],context_plan(rows,0,True));o=RefinementHead(16,'spatial')(p)
    q=score_values(row,o)
    assert q['label_counts']=={'positive':1,'background':1,'ignored':1}
    assert len(q['positive']['current_probability'])==1
