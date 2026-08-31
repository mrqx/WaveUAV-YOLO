import torch
import torch.nn as nn
from torch import Tensor
from ultralytics.nn.modules import C2f, C3

__all__ = ['CGHC3k2']
class HalfConv(nn.Module):
    def __init__(self, dim, n_div=2):
        super().__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        x = torch.cat((x1, x2), 1)
        return x

class CGHalfConv(nn.Module):
    def __init__(self, dim):
        super(CGHalfConv, self).__init__()
        self.div_dim = int(dim / 3)
        self.remainder_dim = dim % 3
        self.p1 = HalfConv(self.div_dim, 2)
        self.p2 = HalfConv(self.div_dim, 2)
        self.p3 = HalfConv(self.div_dim + self.remainder_dim, 2)

    def forward(self, x):
        # 保留输入用于残差连接
        y = x
        # 将输入在通道维度上拆分为三部分
        x1, x2, x3 = torch.split(x, [self.div_dim, self.div_dim, self.div_dim + self.remainder_dim], dim=1)
        # 分别送入对应的 HalfConv 模块
        x1 = self.p1(x1)
        x2 = self.p2(x2)
        x3 = self.p3(x3)
        # 拼接处理后的三个部分
        x = torch.cat((x1, x2, x3), 1)
        # 加上残差，增强训练稳定性和特征表达能力
        return x + y


#YOLOV13改进
class DSConv(nn.Module):
    """The Basic Depthwise Separable Convolution."""

    def __init__(self, c_in, c_out, k=3, s=1, p=None, d=1, bias=False):
        super().__init__()
        if p is None:
            p = (d * (k - 1)) // 2
        self.dw = nn.Conv2d(
            c_in, c_in, kernel_size=k, stride=s,
            padding=p, dilation=d, groups=c_in, bias=bias
        )
        self.pw = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=bias)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return self.act(self.bn(x))

class DSBottleneck_CGHalfConv(nn.Module):


    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        self.cv2 = CGHalfConv(c_) #在这里可以替换一种DSConv，也可以都替换。自己可以做一下消融实验
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y
class DSC3k_CGHalfConv(C3):


    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_CGHalfConv(
                    c_, c_,
                    shortcut=shortcut,
                    e=1.0,
                    k1=k1,
                    k2=k2,
                    d2=d2
                )
                for _ in range(n)
            )
        )

class CGHC3k2(C2f):

    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_CGHalfConv(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_CGHalfConv(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))