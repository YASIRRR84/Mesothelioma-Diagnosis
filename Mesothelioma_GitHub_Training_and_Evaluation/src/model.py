import torch
from torch import nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self,backbone):
        super().__init__()
        if backbone=='resnet50':
            from .resnet import encoder
            self.encoder=encoder()
            d=2048
        else:
            d=32
            self.encoder=nn.Sequential(nn.Conv2d(3,16,3,2,1),nn.BatchNorm2d(16),nn.ReLU(),
                nn.Conv2d(16,32,3,2,1),nn.BatchNorm2d(32),nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.project=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32))
        self.att=nn.Sequential(nn.Linear(d,16),nn.Tanh(),nn.Linear(16,1))
        self.head=nn.Linear(d,2)

    def forward(self,x,ids,mean=False):
        h=torch.cat([self.encoder(a) for a in x.split(32)])
        logit=self.att(h).flatten()
        alpha=[]
        pooled=[]
        for g in ids.unique(sorted=True):
            s=logit[ids==g]
            w=(torch.zeros_like(s) if mean else s).softmax(0)
            alpha.append(w)
            pooled.append(w@h[ids==g])
        return self.head(torch.stack(pooled)),torch.cat(alpha)

def contrast(model,x,y,penalty):
    h=model.encoder(torch.cat([x,y]))
    z=F.normalize(model.project(h),dim=1)
    logits=z@z.T/.07
    logits=logits.masked_fill(torch.eye(len(h),dtype=torch.bool),-1e9)
    targets=(torch.arange(len(h))+len(x))%len(h)
    a,b=h.chunk(2)
    return F.cross_entropy(logits,targets)+penalty*(a-b).square().sum(1).mean()

def cox(risk,time,event):
    valid=time>0
    risk,time,event=risk[valid],time[valid],event[valid].bool()
    if not event.any(): return risk.sum()*0
    at_risk=time[None,:]>=time[event,None]
    denom=torch.logsumexp(risk[None,:].masked_fill(~at_risk,-torch.inf),dim=1)
    return (denom-risk[event]).mean()
