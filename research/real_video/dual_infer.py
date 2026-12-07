"""Use the original YOLO and a separately saved specialist head on local images.
The checkpoint must be from a trusted run of run_dual_head.py.
"""
import argparse,json,hashlib,time,copy
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from phase import letterbox,restore
from dual_head import shared_forward,single_forward,unpack,accept

def prepare(images,size):
    pairs=[letterbox(im,size) for im in images]
    X=torch.from_numpy(np.stack([a[:,:,::-1].copy() for a,m in pairs])).permute(0,3,1,2).float()/255.
    return X,[m for a,m in pairs]

class Detector:
    def __init__(self,weights,head,policy):
        self.spec=json.loads(Path(policy).read_text());self.size=int(self.spec['size'])
        w=Path(weights)
        assert w.is_file() and hashlib.sha256(w.read_bytes()).hexdigest()==self.spec['weights_sha256'],'original weight mismatch'
        self.base=YOLO(str(w)).model.float().eval()
        self.adapted=copy.deepcopy(self.base).eval()
        self.adapted.model[-1].load_state_dict(torch.load(head,map_location='cpu',weights_only=True),strict=True)
    def predict(self,images,budget=.01,method='shared_head'):
        assert images and method in ('raw','head','shared_head','equal_head')
        X,meta=prepare(images,self.size);t=self.spec['policy'][str(budget)]['thresholds'][method]
        if method=='raw':
            p=unpack(single_forward(self.base,X),meta,self.size)
            return [a[a[:,4]>=t[0]] for a in p]
        if method=='head':
            p=unpack(single_forward(self.adapted,X),meta,self.size)
            return [a[a[:,4]>=t[0]] for a in p]
        a,b=shared_forward(self.base,self.adapted,X)
        a,b=unpack(a,meta,self.size),unpack(b,meta,self.size)
        return [accept(p,q,t[0],t[1]) for p,q in zip(a,b)]

def main(args):
    torch.set_num_threads(2);cv2.setNumThreads(2);start=time.monotonic()
    det=Detector(args.weights,args.head,args.policy)
    paths=sorted(p for p in args.frames.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg'))
    assert paths and args.batch>0
    rows=[]
    for i in range(0,len(paths),args.batch):
        group=paths[i:i+args.batch];images=[cv2.imread(str(p)) for p in group]
        if any(im is None for im in images):raise ValueError('unreadable image in batch')
        pp=det.predict(images,args.budget,args.method)
        for path,p in zip(group,pp):
            rows.append(dict(frame=path.name,detections=[dict(xywh=q[:4].tolist(),source_detector_score=float(q[4])) for q in p]))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(method=args.method,budget=args.budget,thresholds=det.spec['policy'][str(args.budget)]['thresholds'][args.method],seconds=time.monotonic()-start,frames=rows),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--frames',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--head',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--method',choices=['raw','head','shared_head','equal_head'],default='shared_head');p.add_argument('--budget',type=float,choices=[0.,.01,.02],default=.01);p.add_argument('--batch',type=int,default=4);main(p.parse_args())
