"""Fixed nonuniform sampling and same-nominal-pixel tiling controls.
No trainable parameters or reference labels in image transformations.
"""
import cv2,numpy as np
from phase import letterbox,restore,fuse
from visual import iou,clip_boxes,suppress
SIZE=1280
VIEWS=('raw','clahe','fovea','split')
A=.60

def coordinate(u,length,a=A):
    # Output coordinate -> input coordinate. Endpoints preserved. Smooth
    # positive derivative: a+3*(1-a)*z^2. Center magnification = 1/a.
    u=np.asarray(u,dtype=float);z=2*u/length-1
    return .5*length*(1+a*z+(1-a)*z**3)

def warp_content(canvas,meta):
    x,y,sx,sy,w,h=meta;nw=round(w*sx);nh=round(h*sy)
    # Pixel-center convention; box coordinates are pixel-edge coordinates.
    mx=(coordinate(np.arange(nw)+.5,nw)-.5).astype(np.float32)
    my=(coordinate(np.arange(nh)+.5,nh)-.5).astype(np.float32)
    xx,yy=np.meshgrid(mx,my);out=canvas.copy()
    out[y:y+nh,x:x+nw]=cv2.remap(canvas[y:y+nh,x:x+nw],xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out

def unwarp_boxes(p,meta):
    x,y,sx,sy,w,h=meta;nw=round(w*sx);nh=round(h*sy)
    p=np.asarray(p,float).reshape(-1,5).copy()
    a=np.clip(p[:,:2]-[x,y],0,[nw,nh]);b=np.clip(p[:,:2]+p[:,2:4]-[x,y],0,[nw,nh])
    lo=np.c_[coordinate(a[:,0],nw),coordinate(a[:,1],nh)]
    hi=np.c_[coordinate(b[:,0],nw),coordinate(b[:,1],nh)]
    p[:,:2]=lo/[sx,sy];p[:,2:4]=(hi-lo)/[sx,sy]
    return clip_boxes(p,w,h)

def contrast(canvas,meta):
    x,y,sx,sy,w,h=meta;nw=round(w*sx);nh=round(h*sy)
    a=canvas.copy();lab=cv2.cvtColor(a[y:y+nh,x:x+nw],cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(lab[:,:,0])
    a[y:y+nh,x:x+nw]=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    return a

def tiles(im):
    h,w=im.shape[:2]
    # Two 55%-extent overlapping crops along the longer axis. Inference
    # at 896 each: 2*896^2 ~= 1280^2 nominal square-input pixels.
    if w>=h:
        k=int(np.ceil(.55*w));return [(im[:,:k],0,0),(im[:,w-k:],w-k,0)]
    k=int(np.ceil(.55*h));return [(im[:k],0,0),(im[h-k:],0,h-k)]

def run_views(frames,detect):
    pairs=[letterbox(im,SIZE) for im in frames];out={}
    for v in VIEWS[:3]:
        ims=[a if v=='raw' else contrast(a,m) if v=='clahe' else warp_content(a,m) for a,m in pairs]
        pp=detect(ims,SIZE);assert len(pp)==len(frames)
        out[v]=[unwarp_boxes(p,m) if v=='fovea' else restore(p,m,'raw',SIZE) for p,(_,m) in zip(pp,pairs)]
    jobs=[t for im in frames for t in tiles(im)]
    squares=[letterbox(a,896) for a,x,y in jobs]
    pp=detect([a for a,m in squares],896);assert len(pp)==len(jobs)
    detections=[]
    for p,(_,m),(im,x,y) in zip(pp,squares,jobs):
        q=restore(p,m,'raw',896);q[:,:2]+=[x,y];detections.append(q)
    out['split']=[suppress(np.vstack(detections[2*i:2*i+2]),.6) for i in range(len(frames))]
    return out

def build_sets(views):
    raw=views['raw'];sets={v:(p,[a[:,4] for a in p]) for v,p in views.items()};stats={}
    for name in VIEWS[1:]:
        union=[];maxs=[];means=[];agree=[];ss=[]
        for a,b in zip(raw,views[name]):
            p,q,s=fuse(a,b)
            union.append(p);maxs.append(q['maximum']);means.append(q['mean']);agree.append(q['agreement']);ss.append(s)
        sets[name+'_max']=(union,maxs);sets[name+'_mean']=(union,means);sets[name+'_agreement']=(raw,agree);stats[name]=ss
    return sets,stats
