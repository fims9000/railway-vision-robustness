"""Observation-weighted union-bound path packing, separate from frozen v2."""
from collections import defaultdict
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from benchmark import iou
from path_optimizer import make_pool

UNIT=5.0

def risk(weights,errors):
    w=np.asarray(weights,dtype=float); e=np.asarray(errors,dtype=float)
    if len(w)!=len(e)+1 or np.any(w<=0) or np.any(e<0) or np.any(e>1):
        raise ValueError('invalid weights/errors')
    s=np.r_[0,np.cumsum(e)]
    return float(sum(w[i]*w[j]*min(1.,s[j]-s[i]) for i in range(len(w)) for j in range(i+1,len(w))))

def local_risk(weights,errors):
    w=np.asarray(weights,dtype=float); e=np.asarray(errors,dtype=float)
    return float(np.sum(w[:-1]*w[1:]*e))

def solve_weighted(es,fs,beta,group=True):
    n=len(fs);w=np.asarray([len(f)/UNIT for f in fs]);nobs=sum(map(len,fs))
    bid=float(beta*w.sum());bfp=float(beta*nobs)
    paths=make_pool(es,n)
    empty=dict(status='empty',pool=0,boxvars=0,idrisk=0.,fprisk=0.,mipgap=0.,budget_id=bid,budget_fp=bfp,max_selected_nodes=1)
    if not paths:return [],[],empty
    costs=[];gains=[];node_paths=defaultdict(list);edge_paths=defaultdict(list)
    for v,(nodes,edges,*_) in enumerate(paths):
        ww=w[list(nodes)];err=[1-es[k]['p'] for k in edges]
        rr=risk(ww,err);total=float(sum(ww[i]*ww[j] for i in range(len(ww)) for j in range(i+1,len(ww))))
        costs.append(rr if group else local_risk(ww,err));gains.append(total-rr)
        for k in nodes:node_paths[k].append(v)
        for k in edges:edge_paths[k].append(v)
    npath=len(paths);boxes=[];byframe=defaultdict(list)
    for k in sorted(edge_paths):
        for j,q in enumerate(es[k]['q']):
            if q>=.5:
                t,b,_=es[k]['fills'][j];v=npath+len(boxes);boxes.append((k,j,float(q)));byframe[t].append((v,b))
    nv=npath+len(boxes);ri=[];ci=[];vals=[];upper=[]
    def add(indices,weights,bound):
        r=len(upper);ri.extend([r]*len(indices));ci.extend(indices);vals.extend(weights);upper.append(bound)
    for v in node_paths.values():add(v,[1.]*len(v),1.)
    add(list(range(npath)),costs,bid)
    if boxes:add(list(range(npath,nv)),[1-q for _,_,q in boxes],bfp)
    for j,(k,_,q) in enumerate(boxes):
        v=edge_paths[k];add([npath+j,*v],[1.,*([-1.]*len(v))],0.)
    for v in byframe.values():
        if len(v)<2:continue
        b=np.array([x[1] for x in v])
        for i,j in np.argwhere(np.triu(iou(b,b)>=.5,1)):add([v[i][0],v[j][0]],[1.,1.],1.)
    A=coo_matrix((vals,(ri,ci)),shape=(len(upper),nv)).tocsc();ub=np.asarray(upper)
    obj=-np.r_[gains,[q for _,_,q in boxes]]
    opt=milp(obj,integrality=np.ones(nv),bounds=Bounds(np.zeros(nv),np.ones(nv)),constraints=LinearConstraint(A,np.full(len(ub),-np.inf),ub),options={'time_limit':1.5,'mip_rel_gap':.01})
    z=np.zeros(nv) if opt.x is None else np.rint(opt.x)
    if opt.x is not None and (np.max(np.abs(z-opt.x))>1e-4 or np.any(A@z>ub+1e-6)):raise ValueError('infeasible integer solution')
    chosen=np.flatnonzero(z[:npath]);edge_ids=sorted({k for v in chosen for k in paths[v][1]})
    links=[es[k] for k in edge_ids];fills=[];rf=0.
    for v in np.flatnonzero(z[npath:]):
        k,j,q=boxes[v];assert k in edge_ids
        t,b,_=es[k]['fills'][j];fills.append((es[k]['i'],t,b));rf+=1-q
    rr=float(sum(costs[v] for v in chosen));assert rr<=bid+1e-6 and rf<=bfp+1e-6
    gap=getattr(opt,'mip_gap',None);gap=float(gap) if gap is not None and np.isfinite(gap) else None
    return links,fills,dict(status=str(opt.status),pool=npath,boxvars=len(boxes),idrisk=rr,fprisk=rf,mipgap=gap,budget_id=bid,budget_fp=bfp,max_selected_nodes=max([1,*[len(paths[v][0]) for v in chosen]]))
