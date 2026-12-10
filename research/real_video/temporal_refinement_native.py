"""Frozen YOLOv8s proposal extraction, shared by training and inference."""
import numpy as np
import torch
from temporal_refinement import proposal_bank,roi_features,target_rows
from dual_infer import prepare
from dual_head import unpack
from detail_detector import extract

class Native:
    def __init__(self,model,size=1792):
        self.model=model.eval();self.size=size
        for p in model.parameters():p.requires_grad_(False)
        self.before={n:v.detach().clone() for n,v in model.state_dict().items()}

    def verify_frozen(self):
        # YOLO Detect caches anchors outside its state dict; all actual
        # parameters and buffers must remain bitwise unchanged.
        assert all(torch.equal(v,self.before[n]) for n,v in self.model.state_dict().items())

    @torch.no_grad()
    def infer(self,image,index,identity,gt=None):
        X,metas=prepare([image],self.size);meta=metas[0]
        maps=extract(self.model,X)[1:]
        pred=self.model.model[-1](list(maps))[0]
        assert pred.ndim==3 and pred.shape[0]==1 and pred.shape[1]==84
        native=unpack(pred,metas,self.size)[0]
        b,stats=proposal_bank(pred[0].detach().cpu().numpy(),native,meta,
                              [v.shape[-2]*v.shape[-1] for v in maps])
        feat=roi_features(maps,b,meta,self.size).half()
        assert bool(torch.isfinite(feat).all())
        row=dict(index=index,id=identity['id'],identity=identity,boxes=b,feat=feat,
                 meta=meta,raw=native,stats=stats)
        # No labels used in extraction, feature generation, or retrieval.
        if gt is not None:row['gt']=gt
        return row
