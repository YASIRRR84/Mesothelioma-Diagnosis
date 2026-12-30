import torch
import torch.nn.functional as F

# Fixed two-vector optical density basis. Preserve the residual.
BASIS=F.normalize(torch.tensor([[.65,.70,.29],[.07,.99,.11]]),dim=1)
INV=torch.linalg.pinv(BASIS)

def stain(x,alpha):
    od=-x.permute(0,2,3,1).clamp_min(1/255).log()
    c=(od@INV).clamp_min(0)
    out=od+(c*alpha[:,None,None,:])@BASIS
    return (-out).exp().clamp(0,1).permute(0,3,1,2)

def view(x,colour=True):
    if colour:
        x=stain(x,.4*torch.rand(len(x),2)-.2)
        x=x*(.85+.3*torch.rand(len(x),1,1,1))+.2*torch.rand(len(x),1,1,1)-.1
    for dim in (2,3):
        x=torch.where(torch.rand(len(x),1,1,1)<.5,x.flip(dim),x)
    return torch.stack([torch.rot90(a,int(k),(1,2)) for a,k in zip(x,torch.randint(4,(len(x),)))]).clamp(0,1)
