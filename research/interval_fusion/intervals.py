"""Forecast-model uncertainty, rectangular robust learning of Choquet fusion.
Three forecast hypotheses; source candidate geometry and spatial covariates fixed.
"""
import numpy as np
from collections import defaultdict
import math
from rescue import anchors,iou
from fusion import Fusion,evidence

def hypotheses(b):
    X=b['X']; variants=[X.copy(),X.copy(),X.copy()]
    a=anchors(b['base']);byframe=defaultdict(list)
    for i,e in enumerate(b['entries']):byframe[e[2]].append((i,e))
    for t,items in byframe.items():
        ind=[i for i,e in items];boxes=np.array([e[4] for i,e in items]);info=a[t]
        ids=sorted({e[0] for e in info});idmap={v:i for i,v in enumerate(ids)}
        for v,mode in zip(variants[1:],['static','velocity']):
            L=np.zeros((len(ind),len(ids)));R=np.zeros_like(L)
            for ident,s,dt,actual,pred in info:
                support=(.85*iou(boxes,actual)[:,0] if mode=='static' else iou(boxes,pred)[:,0])*math.exp(-.12*(dt-1))
                B=L if s==1 else R;j=idmap[ident];B[:,j]=np.maximum(B[:,j],support)
            l=L.max(axis=1,initial=0);r=R.max(axis=1,initial=0)
            independent=np.minimum(l,r);coherent=np.minimum(L,R).max(axis=1,initial=0)
            v[ind,5]=l;v[ind,6]=r;v[ind,7]=independent;v[ind,8]=np.maximum(l,r)
            v[ind,13]=coherent;v[ind,14]=np.maximum(independent-coherent,0)
            v[ind,16]=coherent*v[ind,15]
    return np.stack(variants)

def bounds(S):
    lo=S.min(axis=0);hi=S.max(axis=0)
    # Conflict is a cost; positive-direction criterion is 1-conflict.
    lo[:,14]=S[:,:,14].max(axis=0);hi[:,14]=S[:,:,14].min(axis=0)
    e=np.stack([evidence(s) for s in S]);el=evidence(lo);eh=evidence(hi)
    assert np.allclose(el,e.min(axis=0)) and np.allclose(eh,e.max(axis=0))
    assert np.allclose(lo[:,1:5],hi[:,1:5])
    return lo,hi

def attach(b):
    S=hypotheses(b);lo,hi=bounds(S);b.update(S=S,lo=lo,hi=hi)
    return b

def adversarial_rows(lo,hi,y):
    # For the positive class, the worst logit is attained at lo.
    # For the negative class, the worst logit is attained at hi.
    return np.where(np.asarray(y)[:,None]==1,lo,hi)

class IntervalModel:
    def __init__(self,kind,mode):
        self.model=Fusion(kind)
        self.mode=mode
    def fit(self,X,y,lo,hi,robust=False):
        self.model.fit(adversarial_rows(lo,hi,y) if robust else X,y);return self
    def predict(self,b):
        if self.mode=='nominal':return self.model.predict(b['X'])
        if self.mode=='scenario':return np.min(np.stack([self.model.predict(s) for s in b['S']]),axis=0)
        if self.mode=='lower':return self.model.predict(b['lo'])
        raise ValueError(self.mode)
    def audit(self):
        return dict(**self.model.audit(),decision=self.mode)
