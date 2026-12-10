"""Score/box ablation of already-trained refinement heads."""
import numpy as np
from temporal_refinement import clip_boxes,nms,target_rows

HEADS=("spatial_42","spatial_43","attention_42","attention_43","product_42","product_43")
VARIANTS=("cls_only","quality_only","quality_probability","both_no_reg",
          "cls_only_reg","reg_only","both_reg","cls2_reg")

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(np.asarray(x,float),-40,40)))

def ablation_boxes(row,out,variant):
    z=out["base_logit"].detach().cpu().numpy().astype(float)
    c=out["cls_delta"].detach().cpu().numpy().astype(float)
    cr=out["cls_raw"].detach().cpu().numpy().astype(float)
    q=out["quality"].detach().cpu().numpy().astype(float)
    delta=out["delta"].detach().cpu().numpy().astype(float)
    formulas={
        "cls_only":(z+c,False),
        "quality_only":(z+.5*q,False),
        "quality_probability":(z+.5*sigmoid(q),False),
        "both_no_reg":(z+c+.5*q,False),
        "cls_only_reg":(z+c,True),
        "reg_only":(z,True),
        "both_reg":(z+c+.5*q,True),
        "cls2_reg":(z+2*np.tanh(cr)+.5*q,True),
    }
    if variant not in formulas:raise ValueError(variant)
    score,reg=formulas[variant];b=np.asarray(row["boxes"],float).copy()
    assert len(b)==len(score)==len(delta)
    if reg:
        center=b[:,:2]+b[:,2:4]/2+delta[:,:2]*b[:,2:4]
        b[:,2:4]*=np.exp(delta[:,2:]);b[:,:2]=center-b[:,2:4]/2
    b[:,4]=sigmoid(score)
    return nms(clip_boxes(b,*row["meta"][4:]))

def score_values(row,out):
    labels=target_rows(row["boxes"],row["gt"],row["meta"])["label"]
    z=out["base_logit"].detach().cpu().numpy()
    c=out["cls_delta"].detach().cpu().numpy()
    cr=out["cls_raw"].detach().cpu().numpy()
    q=out["quality"].detach().cpu().numpy()
    vals=dict(base_probability=sigmoid(z),class_residual=c,
        quality_logit=q,current_logit=z+c+.5*q,
        current_probability=sigmoid(z+c+.5*q),
        cls_raw=cr,quality_probability=sigmoid(q))
    result={"label_counts":{name:int((labels==lab).sum()) for lab,name in ((1,"positive"),(0,"background"),(-1,"ignored"))}}
    for lab,name in ((1,"positive"),(0,"background"),(-1,"ignored")):
        m=labels==lab
        result[name]={k:np.asarray(v)[m].tolist() for k,v in vals.items()}
    return result
