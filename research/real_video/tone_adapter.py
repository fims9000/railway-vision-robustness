"""Illumination-conditioned monotone Bernstein tone adaptation.

The detector is frozen and evaluated with fixed batch-normalization statistics.
Train the small tone module by the native detection objective. An identical
head-only training control distinguishes input adaptation from ordinary tuning.
"""
import math
import torch
from torch import nn

class Tone(nn.Module):
    degree=4
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.zeros(self.degree,3))
    def controls(self,x,mask):
        y=.299*x[:,0:1]+.587*x[:,1:2]+.114*x[:,2:3]
        n=mask.sum((2,3)).clamp_min(1.)
        mean=(y*mask).sum((2,3))/n
        var=((y-mean[:,:,None,None]).square()*mask).sum((2,3))/n
        cond=torch.cat([torch.ones_like(mean),2*(mean-.5),2*var.clamp_min(1e-8).sqrt()],1)
        increments=torch.softmax(cond@self.weight.T,dim=1)
        return torch.cat([torch.zeros_like(increments[:,:1]),increments.cumsum(1)],1)
    def forward(self,x,mask):
        c=self.controls(x,mask)
        y=torch.zeros_like(x)
        n=self.degree
        for k in range(n+1):
            y=y+c[:,k,None,None,None]*math.comb(n,k)*x.pow(k)*(1-x).pow(n-k)
        # Half residual blend, strictly increasing with fixed endpoints.
        return torch.where(mask.bool(),.5*x+.5*y,x)

def native_loss(model,batch):
    from ultralytics.utils.loss import v8DetectionLoss
    if not hasattr(model,'criterion') or model.criterion is None:
        model.criterion=v8DetectionLoss(model)
    loss,_=model.criterion(model(batch['img']),batch)
    return loss.sum()
