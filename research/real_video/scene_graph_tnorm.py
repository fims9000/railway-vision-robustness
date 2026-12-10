"""Offline scene-wide path cover with visual re-detection.

Graph nodes are immutable original detector observations; edges link distinct
frames. The graph is solved jointly over a contiguous sequence, not in
overlapping local windows. Interpolated boxes are only search hypotheses.
No ground truth, recursive recovery or synthetic output boxes.
"""
from collections import Counter
import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from visual import iou
from motion import optical_pair, project
from object_window_recheck import gray, pool as window_pool, schedule as window_schedule
from object_gap_recheck import local_candidate, BASES, NMS, CAP, CROP_INPUT
from adaptive_object_tnorm import region_for, GRID

SOURCE_FLOOR=.025
MAX_LINK_GAP=8
MIN_AFFINITY=.20
MAX_CROPS=4
DISTANCE_DECAY=.02
METHODS=('graph_crop','graph_mean','graph_minimum','graph_product','graph_lukasiewicz',
         'window_crop','window_product','weak_crop')
CANDIDATES=('graph_minimum','graph_product','graph_lukasiewicz')
CONTROLS=('graph_crop','graph_mean','window_crop','window_product','weak_crop')
SCHEDULE={'graph_crop':'graph','graph_mean':'graph','graph_minimum':'graph',
    'graph_product':'graph','graph_lukasiewicz':'graph','window_crop':'window',
    'window_product':'window','weak_crop':'weak'}

def tnorm_scores(a,b,c):
    assert np.isfinite([a,b,c]).all() and all(0<=v<=1 for v in (a,b,c))
    return dict(graph_crop=c,graph_mean=(a+b+c)/3,graph_minimum=min(a,b,c),
                graph_product=a*b*c,graph_lukasiewicz=max(0.,a+b+c-2.))

def path_cover(nodes,edges):
    """Global maximum-weight one-predecessor/one-successor DAG path cover.

    Each candidate edge is (source, destination, affinity, reward).
    A private dummy column per source represents an unmatched successor.
    No fixed number of tracks, no repeated node in a track.
    """
    n=len(nodes)
    if n==0:return [],{}
    rr=list(range(n));cc=list(range(n,2*n));vv=[1.1]*n;aff={}
    for a,b,q,reward in edges:
        assert 0<=a<n and 0<=b<n and nodes[a][0]<nodes[b][0]
        assert 0<reward<=1 and 0<q<=1 and (a,b) not in aff
        rr.append(a);cc.append(b);vv.append(1.1-reward);aff[a,b]=q
    cost=coo_matrix((vv,(rr,cc)),shape=(n,2*n)).tocsr()
    i,j=min_weight_full_bipartite_matching(cost)
    nxt={int(a):int(b) for a,b in zip(i,j) if b<n}
    prv={b:a for a,b in nxt.items()}
    assert len(prv)==len(nxt)
    paths=[]
    for a in range(n):
        if a in prv:continue
        row=[a]
        while row[-1] in nxt:row.append(nxt[row[-1]])
        paths.append(row)
    assert sorted(k for p in paths for k in p)==list(range(n))
    selected={(a,b):aff[a,b] for a,b in nxt.items()}
    return paths,selected

def build_graph(images,raw):
    assert len(images)==len(raw)>0 and len({im.shape for im in images})==1
    n=len(raw);g=[gray(im) for im in images];h,w=images[0].shape[:2]
    source=[np.asarray(p,float).reshape(-1,5)[np.asarray(p,float).reshape(-1,5)[:,4]>=SOURCE_FLOOR] for p in raw]
    assert all(np.isfinite(p).all() for p in source)
    nodes=[(t,j) for t,p in enumerate(source) for j in range(len(p))]
    offsets=np.cumsum([0]+[len(p) for p in source]);edges=[];proj={}
    for t in range(n):
        for s in range(t+1,min(n,t+MAX_LINK_GAP+1)):
            a,b=source[t],source[s]
            if not len(a) and not len(b):continue
            ga,scale=g[t];gb,scale_b=g[s];assert ga.shape==gb.shape and scale==scale_b
            f,r=optical_pair(ga,gb)
            pa,qa=project(a[:,:4],f,r,scale);pb,qb=project(b[:,:4],r,f,scale)
            proj[t,s]=(pa,qa);proj[s,t]=(pb,qb)
            if not len(a) or not len(b):continue
            static=iou(a[:,:4],b[:,:4])
            quality=np.sqrt(np.clip(qa[:,None]*qb[None,:],0,1))
            sim=np.sqrt(iou(pa,b[:,:4])*iou(a[:,:4],pb))
            affinity=np.clip(quality*sim+(1-quality)*.8*static,0,1)*math.exp(-.10*(s-t-1))
            conf=.25+.75*np.sqrt(a[:,4,None]*b[None,:,4])
            for i,j in zip(*np.nonzero(affinity>=MIN_AFFINITY)):
                q=float(affinity[i,j]);reward=float((q-MIN_AFFINITY+1e-6)*conf[i,j])
                edges.append((int(offsets[t]+i),int(offsets[s]+j),q,reward))
    paths,selected=path_cover(nodes,edges)
    tracks=[[(nodes[k][0],nodes[k][1],source[nodes[k][0]][nodes[k][1]]) for k in p] for p in paths]
    stats=dict(graph_nodes=len(nodes),graph_edges=len(edges),graph_links=len(selected),
        graph_tracks=len(paths),graph_multiframe_tracks=sum(len(p)>=2 for p in paths),
        graph_long_tracks=sum(nodes[p[-1]][0]-nodes[p[0]][0]>6 for p in paths),
        graph_gap_links=sum(nodes[b][0]-nodes[a][0]>1 for a,b in selected),
        graph_long_gap_links=sum(nodes[b][0]-nodes[a][0]>3 for a,b in selected),
        graph_max_span=max((nodes[p[-1]][0]-nodes[p[0]][0]+1 for p in paths),default=0))
    return dict(source=source,nodes=nodes,paths=paths,selected=selected,tracks=tracks,
        projections=proj,stats=stats,width=w,height=h)

def witness(path,edges,t,times,source):
    """Select best distinct original observations on each side.

    Path reliability is the weakest edge on the intervening subpath. The
    final T-norm is NOT iterated over all frames, avoiding length collapse.
    A target at an observed weak node excludes that node as a witness.
    """
    vals=[]
    for j,k in enumerate(path):
        s=times[k][0]
        if s==t:continue
        if s<t:
            z=j
            while z+1<len(path) and times[path[z]][0]<t:z+=1
            if times[path[z]][0]<t:continue
            chain=range(j,z)
        else:
            z=j
            while z>0 and times[path[z]][0]>t:z-=1
            if times[path[z]][0]>t:continue
            chain=range(z,j)
        q=min((edges[path[i],path[i+1]] for i in chain),default=1.)
        p=float(source[s][times[k][1],4])
        value=min(p,q)*math.exp(-DISTANCE_DECAY*abs(s-t))
        vals.append((value,s))
    left=sorted((v for v in vals if v[1]<t),key=lambda v:(-v[0],v[1]))
    right=sorted((v for v in vals if v[1]>t),key=lambda v:(-v[0],v[1]))
    best=[left[0],right[0]] if left and right else (left or right)[:2]
    if len(best)!=2:return None
    assert best[0][1]!=best[1][1] and t not in (best[0][1],best[1][1])
    return best

def clip_seed(b,w,h):
    b=np.asarray(b,float);a=np.clip(b[:2],[0,0],[w,h]);z=np.clip(b[:2]+b[2:],[0,0],[w,h])
    return np.r_[a,z-a] if np.isfinite(b).all() and ((z-a)>0).all() else None

def gap_seed(g,ta,ia,tb,ib,t):
    a=g['source'][ta][ia,:4];b=g['source'][tb][ib,:4];u=(t-ta)/(tb-ta)
    linear=(1-u)*a+u*b;v=[];w=[]
    for s,i,wt in ((ta,ia,1-u),(tb,ib,u)):
        pair=g['projections'].get((s,t))
        if pair is not None:
            p,q=pair
            if np.isfinite(p[i]).all() and q[i]>0:v.append(p[i]);w.append(float(q[i])*wt)
    # Blend reliable projections with constant-velocity geometry. Both are
    # search locations only; neither may be emitted directly.
    seed=(linear*.25+np.average(v,axis=0,weights=w)*.75) if w else linear
    return clip_seed(seed,g['width'],g['height'])

def graph_candidates(g,raw):
    n=len(raw);w,h=g['width'],g['height'];rows=[[] for _ in raw]
    nodes=g['nodes'];edges=g['selected'];source=g['source']
    def add(t,seed,path,track,kind):
        if seed is None:return
        strong=raw[t][raw[t][:,4]>=.4]
        if iou(seed,strong[:,:4]).max(initial=0)>=.5:return
        ev=witness(path,edges,t,nodes,source)
        if ev is None:return
        region=region_for(seed,w,h)
        if region is None:return
        a,b=[float(x[0]) for x in ev]
        rows[t].append(dict(id=len(rows[t]),seed=seed,region=region,e=(a,b),
            frames=tuple(x[1] for x in ev),support=2,track=track,kind=kind,
            rank=(a+b)/2))
    for k,path in enumerate(g['paths']):
        if len(path)<2:continue
        for j in path:
            t,i=nodes[j];p=source[t][i]
            if p[4]<.4:add(t,p[:4].copy(),path,k,'weak_node')
        for a,b in zip(path,path[1:]):
            ta,ia=nodes[a];tb,ib=nodes[b]
            for t in range(ta+1,tb):
                add(t,gap_seed(g,ta,ia,tb,ib,t),path,k,'bracketed_gap')
    return rows

def select(rows):
    out=[]
    for r in sorted(rows,key=lambda a:(-a['rank'],a['id'])):
        if len(out)>=MAX_CROPS:break
        if not any(iou(r['seed'],q['seed'])[0,0]>=NMS for q in out):out.append(r)
    return out

def weak_candidates(raw,w,h):
    out=[];strong=raw[raw[:,4]>=.4]
    for p in raw[(raw[:,4]>=SOURCE_FLOOR)&(raw[:,4]<.4)]:
        seed=p[:4].copy()
        if iou(seed,strong[:,:4]).max(initial=0)>=.5:continue
        reg=region_for(seed,w,h)
        if reg is not None:out.append(dict(id=len(out),seed=seed,region=reg,rank=float(p[4]),kind='weak_single'))
    return out

def window_candidates(g,raw,t):
    near={}
    for s in range(max(0,t-3),min(len(raw),t+4)):
        if s==t:continue
        p,q=g['projections'].get((s,t),(np.empty((0,4)),np.empty(0)))
        if not len(p):near[s]=np.empty((0,6));continue
        a=np.clip(p[:,:2],[0,0],[g['width'],g['height']])
        b=np.clip(p[:,:2]+p[:,2:],[0,0],[g['width'],g['height']])
        keep=(q>=.25)&((b-a)>0).all(1)&np.isfinite(p).all(1)
        near[s]=np.c_[a,b-a,g['source'][s][:,4],q][keep]
    return window_pool(raw[t],near,t,g['width'],g['height'])[0]

def plan_scene(images,raw):
    g=build_graph(images,raw);rows=graph_candidates(g,raw);plans=[]
    for t in range(len(raw)):
        weak=weak_candidates(raw[t],g['width'],g['height'])
        window=window_candidates(g,raw,t)
        plans.append(dict(all={'graph':rows[t],'window':window,'weak':weak},
            schedules={'graph':select(rows[t]),'window':window_schedule(window,'product'),'weak':select(weak)}))
    return g,plans

def recheck_frame(im,plan,infer):
    cache={};local={};diag=Counter()
    for name,rows in plan['schedules'].items():
        assert len(rows)<=MAX_CROPS
        result=[]
        for q in rows:
            region=q['region'];x,y,X,Y=region
            if region not in cache:cache[region]=np.asarray(infer(im[y:Y,x:X],CROP_INPUT),float).reshape(-1,5)
            v=local_candidate(q,cache[region])
            if v is None:continue
            p,agreement=v;c=float(p[4])
            if name=='graph':scores=tnorm_scores(*q['e'],c)
            elif name=='window':scores=dict(window_crop=c,window_product=q['e'][0]*q['e'][1]*c)
            else:scores=dict(weak_crop=c)
            result.append(dict(box=p,scores=scores,seed=q['seed'],kind=q.get('kind','window'),
                query_id=q['id'],agreement=agreement))
        local[name]=result
        diag[name+'_queries']=len(rows);diag[name+'_returns']=len(result)
    diag['physical_crop_calls']=len(cache)
    return local,diag

def output(raw,local,base,method,threshold):
    assert base in BASES and method in METHODS
    original=raw[raw[:,4]>=base]
    out=list(original.copy())
    for r in sorted(local[SCHEDULE[method]],key=lambda r:-r['scores'][method]):
        s=r['scores'][method]
        if s<threshold or len(out)>=CAP:continue
        b=r['box']
        if iou(b[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<NMS:
            out.append(np.r_[b[:4],s])
    result=np.asarray(out,float).reshape(-1,5)
    assert np.array_equal(result[:len(original)],original)
    return result
