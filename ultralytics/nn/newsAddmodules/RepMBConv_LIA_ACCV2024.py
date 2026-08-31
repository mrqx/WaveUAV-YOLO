import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange, Reduce
from ultralytics.nn.modules import  C3, C2f
__all__ = ['RMBC3k2', 'DSC3k2_RMBC_LA']

def pad_tensor(t, pattern):
    pattern = pattern.view(1, -1, 1, 1)
    t = F.pad(t, (1, 1, 1, 1), 'constant', 0)
    t[:, :, 0:1, :] = pattern
    t[:, :, -1:, :] = pattern
    t[:, :, :, 0:1] = pattern
    t[:, :, :, -1:] = pattern

    return t

class RepMBConv(nn.Module):
    def __init__(self, n_feat, ratio=2):
        super().__init__()
        i_feat = n_feat * ratio
        self.expand_conv = nn.Conv2d(n_feat, i_feat, 1, 1, 0)
        self.fea_conv = nn.Conv2d(i_feat, i_feat, 3, 1, 0)
        self.reduce_conv = nn.Conv2d(i_feat, n_feat, 1, 1, 0)
        self.se = ASR(i_feat)

    def forward(self, x):
        if hasattr(self, 'conv'):
            return self.conv(x)
        else:
            out = self.expand_conv(x)
            out_identity = out

            # explicitly padding with bias for reparameterizing in the test phase
            b0 = self.expand_conv.bias
            out = pad_tensor(out, b0)
            out = self.fea_conv(out)
            out = self.se(out) + out_identity
            out = self.reduce_conv(out)
            out = out + x

            return out
    def switch_to_deploy(self):
        n_feat, _, _, _ = self.reduce_conv.weight.data.shape
        self.conv = nn.Conv2d(n_feat, n_feat, 3, 1, 1)

        k0 = self.expand_conv.weight.data
        b0 = self.expand_conv.bias.data

        k1 = self.fea_conv.weight.data
        b1 = self.fea_conv.bias.data

        k2 = self.reduce_conv.weight.data
        b2 = self.reduce_conv.bias.data

        # first step: remove the ASR
        a = self.se.se(self.se.tensor)

        k1 = k1 * (a.permute(1, 0, 2, 3))
        b1 = b1 * (a.view(-1))

        # second step: remove the middle identity
        for i in range(2 * n_feat):
            k1[i, i, 1, 1] += 1.0

            # third step: merge the first 1x1 convolution and the next 3x3 convolution
        merge_k0k1 = F.conv2d(input=k1, weight=k0.permute(1, 0, 2, 3))
        merge_b0b1 = b0.view(1, -1, 1, 1) * torch.ones(1, 2 * n_feat, 3, 3).to(b0.device)  # .cuda()
        merge_b0b1 = F.conv2d(input=merge_b0b1, weight=k1, bias=b1)

        # third step: merge the remain 1x1 convolution
        merge_k0k1k2 = F.conv2d(input=merge_k0k1.permute(1, 0, 2, 3), weight=k2).permute(1, 0, 2, 3)
        merge_b0b1b2 = F.conv2d(input=merge_b0b1, weight=k2, bias=b2).view(-1)

        # last step: remove the global identity
        for i in range(n_feat):
            merge_k0k1k2[i, i, 1, 1] += 1.0

        self.conv.weight.data = merge_k0k1k2.float()
        self.conv.bias.data = merge_b0b1b2.float()

        for para in self.parameters():
            para.detach_()

        self.__delattr__('expand_conv')
        self.__delattr__('fea_conv')
        self.__delattr__('reduce_conv')
        self.__delattr__('se')

class ASR(nn.Module):
    def __init__(self, n_feat, ratio=2):
        super().__init__()
        self.n_feat = n_feat
        self.tensor = nn.Parameter(
            0.1 * torch.ones((1, n_feat, 1, 1)),
            requires_grad=True
        )
        self.se = nn.Sequential(
            Reduce('b c 1 1 -> b c', 'mean'),
            nn.Linear(n_feat, n_feat // 4, bias=False),
            nn.SiLU(),
            nn.Linear(n_feat // 4, n_feat, bias=False),
            nn.Sigmoid(),
            Rearrange('b c -> b c 1 1')
        )
        self.init_weights()

    def init_weights(self):
        # to make sure the inital [0.5,0.5,...,0.5]
        self.se[1].weight.data.fill_(1)
        self.se[3].weight.data.fill_(1)

    def forward(self, x):
        attn = self.se(self.tensor)
        x = attn * x
        return x
class SoftPooling2D(torch.nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super(SoftPooling2D, self).__init__()
        self.avgpool = torch.nn.AvgPool2d(kernel_size, stride, padding, count_include_pad=False)

    def forward(self, x):
        x_exp = torch.exp(x)
        x_exp_pool = self.avgpool(x_exp)
        x = self.avgpool(x_exp * x)
        return x / x_exp_pool
class LocalAttention(nn.Module):
    ''' attention based on local importance'''

    def __init__(self, channels, f=16):
        super().__init__()
        self.body = nn.Sequential(
            # sample importance
            nn.Conv2d(channels, f, 1),
            SoftPooling2D(7, stride=3),
            nn.Conv2d(f, f, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(f, channels, 3, padding=1),
            # to heatmap
            nn.Sigmoid(),
        )
        self.gate = nn.Sequential(
            nn.Sigmoid(),
        )
    def forward(self, x):
        ''' forward '''
        # interpolate the heat map
        g = self.gate(x[:, :1].clone())
        w = F.interpolate(self.body(x), (x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        return x * w * g  # (w + g) #self.gate(x, w)

class DSBottleneck_RepMBConv(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1,den=None):
        super().__init__()
        c_ = int(c2 * e)
        # self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        # self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.cv1 = RepMBConv(c1)#在这里可以替换一种DSConv，也可以都替换。自己可以做一下消融实验
        self.cv2 = RepMBConv(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y
class DSC3k_RepMBConv(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1,den=None):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_RepMBConv(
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
class RMBC3k2(C2f):
    def __init__(self,c1,c2,n=1,den=None, dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_RepMBConv(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2, den=den)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_RepMBConv(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2, den=den)for _ in range(n))


class DSBottleneck_RepMBConv_LocalAttention(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1,den=None):
        super().__init__()
        c_ = int(c2 * e)
        # self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        # self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.cv1 = RepMBConv(c1)#在这里可以替换一种DSConv，也可以都替换。自己可以做一下消融实验
        self.cv2 = RepMBConv(c2)
        self.attention = LocalAttention(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

class DSC3k_RepMBConv_LA(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1,den=None):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_RepMBConv_LocalAttention(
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
class DSC3k2_RMBC_LA(C2f):
    def __init__(self,c1,c2,n=1,den=None, dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_RepMBConv_LA(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2, den=den)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_RepMBConv_LocalAttention(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2, den=den)for _ in range(n))




