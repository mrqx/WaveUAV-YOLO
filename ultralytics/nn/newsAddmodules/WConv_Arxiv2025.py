import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
from ultralytics.nn.modules.conv import autopad
from ultralytics.nn.modules import  C3, C2f

__all__ = ['WConv2d','WC3k2']
class WConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, den, stride=1, padding=1, groups=1, dilation=1, bias=False):
        super(WConv2d, self).__init__()
        self.stride = _pair(stride)
        self.kernel_size = _pair(kernel_size)
        self.padding = autopad(self.kernel_size, d=dilation)
        self.groups = groups
        self.dilation = _pair(dilation)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        device = torch.device('cpu')
        self.register_buffer('alfa', torch.cat([torch.tensor(den, device=device),torch.tensor([1.0], device=device),torch.flip(torch.tensor(den, device=device), dims=[0])]))
        self.register_buffer('Phi', torch.outer(self.alfa, self.alfa))

        if self.Phi.shape != self.kernel_size:
            raise ValueError(f"Phi shape {self.Phi.shape} must match kernel size {self.kernel_size}")

    def forward(self, x):
        Phi = self.Phi.to(x.device)
        weight_Phi = self.weight * Phi
        return F.conv2d(x, weight_Phi, bias=self.bias, stride=self.stride, padding=self.padding, groups=self.groups, dilation=self.dilation)
#YOLOV13改进
class DSBottleneck_WConv2d(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1,den=None):
        super().__init__()
        c_ = int(c2 * e)
        # self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        # self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.cv1 = WConv2d(c1, c_, 3, den, padding=3 // 2) #在这里可以替换一种DSConv，也可以都替换。自己可以做一下消融实验
        self.cv2 = WConv2d(c_, c2, 3, den, padding=3 // 2)

        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y
class DSC3k_WConv2d(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1,den=None):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_WConv2d(
                    c_, c_,
                    shortcut=shortcut,
                    e=1.0,
                    k1=k1,
                    k2=k2,
                    d2=d2,
                    den=den
                )
                for _ in range(n)
            )
        )

# class DSC3k2(C2f):
class WC3k2(C2f):
    def __init__(self,c1,c2,n=1,den=None, dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_WConv2d(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2, den=den)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_WConv2d(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2, den=den)for _ in range(n))