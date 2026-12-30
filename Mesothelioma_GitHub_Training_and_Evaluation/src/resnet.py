"""ResNet-50 bottleneck encoder initialized from scratch."""
from torch import nn

class Bottleneck(nn.Module):
    def __init__(self,inc,w,stride):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(inc,w,1,bias=False),nn.BatchNorm2d(w),nn.ReLU(),
            nn.Conv2d(w,w,3,stride,1,bias=False),nn.BatchNorm2d(w),nn.ReLU(),
            nn.Conv2d(w,4*w,1,bias=False),nn.BatchNorm2d(4*w))
        self.short=nn.Identity() if inc==4*w and stride==1 else nn.Sequential(
            nn.Conv2d(inc,4*w,1,stride,bias=False),nn.BatchNorm2d(4*w))

    def forward(self,x):
        return (self.branch(x)+self.short(x)).relu()

def encoder():
    blocks=[nn.Conv2d(3,64,7,2,3,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(3,2,1)]
    inc=64
    for w,count in zip([64,128,256,512],[3,4,6,3]):
        for j in range(count):
            blocks.append(Bottleneck(inc,w,2 if j==0 and w>64 else 1))
            inc=w*4
    return nn.Sequential(*blocks,nn.AdaptiveAvgPool2d(1),nn.Flatten())
