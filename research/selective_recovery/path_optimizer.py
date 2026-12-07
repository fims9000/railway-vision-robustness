"""Bounded-path joint risk optimization. MILP on an explicit candidate pool.

Group loss is a union-bound score if edge probabilities are valid.
The optimizer works with estimated probabilities and a finite path pool.
"""
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from benchmark import chain_risk,iou
MAX_NODES=5
OUT_DEGREE=3
MIN_SCORE=.5
TIME_LIMIT=1.5


def make_pool(es,n):
    out=defaultdict(list)
    for k,e in enumerate(es):
        if e['p']>MIN_SCORE:out[e['i']].append(k)
    for i,ls in out.items():ls.sort(key=lambda k:(-es[k]['p'],es[k]['j']));out[i]=ls[:OUT_DEGREE]
    paths=[]
    def walk(nodes,edges):
        if len(nodes)>1:
            err=[1-es[k]['p'] for k in edges];risk=chain_risk(err);total=len(nodes)*(len(nodes)-1)/2
            paths.append((tuple(nodes),tuple(edges),risk,total-risk,sum(err)))
        if len(nodes)<MAX_NODES:
            for k in out.get(nodes[-1],[]):
                j=es[k]['j']
                if j not in nodes:walk(nodes+[j],edges+[k])
    for i in range(n):walk([i],[])
    return paths


def solve(es,n,bid,bfp,group=True,time_limit=TIME_LIMIT):
    paths=make_pool(es,n)
    if not paths:return [],[],dict(status='empty',pool=0,boxvars=0,idrisk=0.,fprisk=0.,mipgap=0.)
    edge_paths=defaultdict(list);node_paths=defaultdict(list)
    for v,(nodes,edges,*_) in enumerate(paths):
        for k in nodes:node_paths[k].append(v)
        for k in edges:edge_paths[k].append(v)
    npath=len(paths);boxes=[];byframe=defaultdict(list)
    for k in sorted(edge_paths):
        e=es[k]
        for j,q in enumerate(e['q']):
            if q>=MIN_SCORE:
                t,b,_=e['fills'][j];v=npath+len(boxes);boxes.append((k,j,float(q)));byframe[t].append((v,b))
    nv=npath+len(boxes);rr=[];cc=[];dd=[];ub=[]
    def add(indices,weights,upper):
        r=len(ub);rr.extend([r]*len(indices));cc.extend(indices);dd.extend(weights);ub.append(upper)
    for ls in node_paths.values():add(ls,[1.]*len(ls),1.)
    risk=[p[2] if group else p[4] for p in paths];add(list(range(npath)),risk,bid)
    if boxes:add(list(range(npath,nv)),[1-q for _,_,q in boxes],bfp)
    for j,(k,_,q) in enumerate(boxes):
        ls=edge_paths[k];add([npath+j,*ls],[1.,*([-1.]*len(ls))],0.)
    for items in byframe.values():
        if len(items)<2:continue
        a=np.array([b for _,b in items]);ij=np.argwhere(np.triu(iou(a,a)>=.5,1))
        for i,j in ij:add([items[i][0],items[j][0]],[1.,1.],1.)
    A=coo_matrix((dd,(rr,cc)),shape=(len(ub),nv)).tocsc();ub=np.asarray(ub)
    # Lower bound on expected number of correct connected pairs, plus expected
    # correct added detections. In local ablation, change ONLY the risk budget.
    obj=-np.r_[[p[3] for p in paths],[q for _,_,q in boxes]]
    opt=milp(obj,integrality=np.ones(nv),bounds=Bounds(np.zeros(nv),np.ones(nv)),constraints=LinearConstraint(A,np.full(len(ub),-np.inf),ub),options={'time_limit':time_limit,'mip_rel_gap':.01})
    status=str(opt.status);z=np.zeros(nv) if opt.x is None else np.rint(opt.x)
    if opt.x is not None and (np.max(np.abs(z-opt.x))>1e-4 or np.any(A@z>ub+1e-6)):raise ValueError('infeasible integer solution')
    chosen=np.flatnonzero(z[:npath]);edge_ids=sorted({k for v in chosen for k in paths[v][1]});links=[es[k] for k in edge_ids];fills=[];rf=0.
    for v in np.flatnonzero(z[npath:]):
        k,j,q=boxes[v];assert k in edge_ids;t,b,_=es[k]['fills'][j];fills.append((es[k]['i'],t,b));rf+=1-q
    ri=float(sum(risk[v] for v in chosen));assert ri<=bid+1e-6 and rf<=bfp+1e-6
    gap=getattr(opt,'mip_gap',None);gap=float(gap) if gap is not None and np.isfinite(gap) else None
    return links,fills,dict(status=status,pool=npath,boxvars=len(boxes),idrisk=ri,fprisk=rf,mipgap=gap,objective=float(-obj@z))
