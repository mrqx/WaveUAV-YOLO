import torch
import torch.nn as nn
import numpy as np
from ultralytics.nn.modules import Conv, C2f, C3
from ultralytics.nn.modules.block import DSConv

__all__  = ['FourierConv','DSC3k2_FourierConv']
def complexinit(weights_real, weights_imag, criterion):
    output_chs, input_chs, num_rows, num_cols = weights_real.shape
    fan_in = input_chs
    fan_out = output_chs
    if criterion == 'glorot':
        s = 1. / np.sqrt(fan_in + fan_out) / 4.
    elif criterion == 'he':
        s = 1. / np.sqrt(fan_in) / 4.
    else:
        raise ValueError('Invalid criterion: ' + criterion)

    rng = np.random.RandomState()
    kernel_shape = weights_real.shape
    modulus = rng.rayleigh(scale=s, size=kernel_shape)
    phase = rng.uniform(low=-np.pi, high=np.pi, size=kernel_shape)
    weight_real = modulus * np.cos(phase)
    weight_imag = modulus * np.sin(phase)
    weights_real.data = torch.Tensor(weight_real)
    weights_imag.data = torch.Tensor(weight_imag)

class FourierConv(nn.Module):
    def __init__(self, input_chs:int, output_chs:int, HW:int, stride=1, init='he'):
        super(FourierConv, self).__init__()
        num_rows = HW
        num_cols = HW
        self.weights_real = nn.Parameter(torch.Tensor(1, input_chs, num_rows, int(num_cols//2 + 1)))
        self.weights_imag = nn.Parameter(torch.Tensor(1, input_chs, num_rows, int(num_cols//2 + 1)))
        complexinit(self.weights_real, self.weights_imag, init)
        self.size = (num_rows, num_cols)
        self.stride = stride
        self.conv = Conv(input_chs, output_chs, 1 if stride == 1 else 3, s=stride)
    def forward(self, x):
        x = torch.fft.rfftn(x, dim=(-2, -1), norm=None)
        x_real, x_imag = x.real, x.imag
        y_real = torch.mul(x_real, self.weights_real) - torch.mul(x_imag, self.weights_imag)
        y_imag = torch.mul(x_real, self.weights_imag) + torch.mul(x_imag, self.weights_real)
        x = torch.fft.irfftn(torch.complex(y_real, y_imag), s=self.size, dim=(-2, -1), norm=None)
        x = self.conv(x)
        return x

#YOLOV13改进
class DSBottleneck_FourierConv(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3,k2=5, d2=1,HW=None):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        # self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        # self.cv1 = FourierConv(c1, c_, HW)   #在这里可以替换一种FourierConv，也可以都替换。自己可以做一下消融实验
        self.cv2 = FourierConv(c_, c2, HW)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y
class DSC3k_FourierConv(C3):

    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1,HW=None):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_FourierConv(
                    c_, c_,
                    shortcut=shortcut,
                    e=1.0,
                    k1=k1,
                    k2=k2,
                    d2=d2,HW=HW
                )
                for _ in range(n)
            )
        )

# class DSC3k2(C2f):
class DSC3k2_FourierConv(C2f):
    def __init__(self,c1,c2,n=1,HW=None,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_FourierConv(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2,HW=HW)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_FourierConv(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2,HW=HW)for _ in range(n))

