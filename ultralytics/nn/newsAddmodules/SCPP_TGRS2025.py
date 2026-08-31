import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv, C3, C2f
from ultralytics.nn.modules.block import DSC3k, DSBottleneck, FuseModule, C3AH
import torch
from torch import nn
from torch.nn import init

__all__ = ['SCPP', 'HyperACE_SCPP', 'DSC3k2_SCPP']

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn
# 确保所有激活函数禁用inplace操作
class SEAttention(nn.Module):
    def __init__(self, channel=512, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=False),  # 禁用inplace
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)  # 非原地操作


class ScaleAwareModule(nn.Module):
    def __init__(self, channels, dilation_rates=(1, 3, 5), se_reduction=16):
        super().__init__()
        self.channels = channels
        self.dil_rates = dilation_rates

        self.branches = nn.ModuleList()
        for d in dilation_rates:
            branch = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=False),  # 禁用inplace
                SEAttention(channels, reduction=se_reduction),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=False)  # 禁用inplace
            )
            self.branches.append(branch)

        self.attn_conv = nn.Conv2d(channels, len(dilation_rates), kernel_size=1, bias=False)

    def forward(self, x):
        # 修复：使用stack+sum避免原地累加
        outs = [br(x) for br in self.branches]
        sum_feats = torch.stack(outs, dim=0).sum(dim=0)  # 显式创建新张量

        logits = self.attn_conv(sum_feats)
        attn1, attn2, attn3 = torch.split(F.softmax(logits, dim=1), [1, 1, 1], dim=1)
        fused = attn1 * outs[0] + attn2 * outs[1] + attn3 * outs[2]
        return fused


class SCPP(nn.Module):
    def __init__(self, in_channels, out_channels=None, se_reduction=16, dilation_rates=(1, 3, 5)):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels

        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=False)  # 禁用inplace
        )

        self.scale_module = ScaleAwareModule(in_channels, dilation_rates=dilation_rates, se_reduction=se_reduction)

        self.global_fc = nn.Sequential(
            nn.Linear(in_channels, in_channels, bias=True),
            nn.ReLU(inplace=False)  # 禁用inplace
        )

        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels * 3, self.out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(inplace=False)  # 禁用inplace
        )

    def forward(self, x):
        B, C, H, W = x.shape
        local = self.conv1x1(x)

        scale_fused = self.scale_module(x)

        gap = F.adaptive_avg_pool2d(x, 1).view(B, C)
        g = self.global_fc(gap)
        g = g.view(B, C, 1, 1).expand(-1, -1, H, W)

        cat = torch.cat([scale_fused, local, g], dim=1)
        out = self.out_conv(cat)
        return out

#YOLOV13改进
class HyperACE_SCPP(nn.Module):
    def __init__(self, c1, c2, n=1, num_hyperedges=8, dsc3k=True, shortcut=False, e1=0.5, e2=1, context="both",
                 channel_adjust=True):
        super().__init__()
        self.c = int(c2 * e1)
        self.cv1 = Conv(c1, 3 * self.c, 1, 1)
        self.cv2 = Conv((4 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            DSC3k(self.c, self.c, 2, shortcut, k1=3, k2=7) if dsc3k else DSBottleneck(self.c, self.c, shortcut=shortcut)
            for _ in range(n)
        )
        self.fuse = FuseModule(c1, channel_adjust)
        self.branch1 = C3AH(self.c, self.c, e2, num_hyperedges, context)
        self.branch2 = C3AH(self.c, self.c, e2, num_hyperedges, context)
        self.att = SCPP(c2,c2)

    def forward(self, X):
        x = self.fuse(X)
        y = list(self.cv1(x).chunk(3, 1))
        out1 = self.branch1(y[1])
        out2 = self.branch2(y[1])
        y.extend(m(y[-1]) for m in self.m)
        y[1] = out1
        y.append(out2)
        return self.att(self.cv2(torch.cat(y, 1)))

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

class DSBottleneck_SCPP(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.add = shortcut and c1 == c2
        self.att = SCPP(c2,c2)
    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return self.att(x + y) if self.add else self.att(y)
class DSC3k_SCPP(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_SCPP(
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

class DSC3k2_SCPP(C2f):
    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_SCPP(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_SCPP(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))



if __name__ == "__main__":
    input_tensor = torch.randn(1, 32, 128, 128)  # 输入形状 [B, C, H, W]
    model = SCPP(in_channels=32, out_channels=32)
    # 前向传播
    output = model(input_tensor)
    # 打印模型结构和输入/输出形状信息
    print("\n", model)
    print("输入张量形状:", input_tensor.shape)
    print("输出张量形状:", output.shape)
