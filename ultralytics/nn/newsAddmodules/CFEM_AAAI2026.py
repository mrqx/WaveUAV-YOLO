import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import C3, C2f, Conv
from ultralytics.nn.modules.block import DSC3k, DSBottleneck, FuseModule, C3AH

__all__ = ['HyperACE_CFEM','DSC3k2_CFEM']
def weight_init(module):
    for n, m in module.named_children():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm1d):
            nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Sequential):
            weight_init(m)
        elif isinstance(m, nn.ReLU) or isinstance(m, nn.GELU) or isinstance(m, nn.LeakyReLU) or isinstance(m,
                                                                                                           nn.AdaptiveAvgPool2d) or isinstance(
                m, nn.AdaptiveMaxPool2d) or isinstance(m, nn.ReLU6) or isinstance(m, nn.MaxPool2d) or isinstance(m,
                                                                                                                 nn.Softmax) or isinstance(
                m, nn.Sigmoid):
            pass
        elif isinstance(m, nn.ModuleList):
            weight_init(m)
        else:
            m.initialize()
class CoordAtt(nn.Module):

    def __init__(self, channels, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)  # [B, C, H, 1]
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # [B, C, W, 1]
        y = torch.cat([x_h, x_w], dim=2)  # [B, C, H+W, 1]
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # [B, C, 1, W]
        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        out = identity * a_h * a_w
        return out

    def initialize(self):
        weight_init(self)


class GFM_CoordAtt(nn.Module):
    def __init__(self, channels, alpha_init=0.1, reduction=32):
        super().__init__()
        self.coord_att = CoordAtt(channels, reduction)
        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        self.fg_weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.bg_weight = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.gate_conv = nn.Sequential(
            nn.Conv2d(1, channels, 1),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )
        self.fusion_conv = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, Ft, P_fg, P_bg):
        if P_fg.size()[2:] != Ft.size()[2:]:
            P_fg = F.interpolate(P_fg, size=Ft.size()[2:], mode='bilinear', align_corners=False)
        if P_bg.size()[2:] != Ft.size()[2:]:
            P_bg = F.interpolate(P_bg, size=Ft.size()[2:], mode='bilinear', align_corners=False)

        epsilon = 1e-6

        prob_fg = (self.fg_weight * P_fg) / (self.fg_weight * P_fg + self.bg_weight * P_bg + epsilon)  # [B, 1, H, W]

        gate = self.gate_conv(prob_fg)  # [B, C, H, W]
        F_mod = Ft + self.alpha * (Ft * gate)
        F_fuse = self.fusion_conv(torch.cat([Ft, F_mod], dim=1))
        F_ca = self.coord_att(F_fuse)
        return F_ca

    def initialize(self):
        weight_init(self)


class Conv1x1(nn.Module):
    def __init__(self, inplanes, planes):
        super(Conv1x1, self).__init__()
        self.conv = nn.Conv2d(inplanes, planes, 1)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x

    def initialize(self):
        weight_init(self)


class ConvBNR(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, bias=False):
        super(ConvBNR, self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size, stride=stride, padding=dilation, dilation=dilation, bias=bias),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

    def initialize(self):
        weight_init(self)


class getAlpha(nn.Module):
    def __init__(self, in_channels):
        super(getAlpha, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channels, 1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

    def initialize(self):
        weight_init(self)


class ADF(nn.Module):
    def __init__(self, channel):
        super(ADF, self).__init__()
        self.F1 = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        )
        self.F2 = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        )
        self.conv3_1 = ConvBNR(channel, channel)
        self.conv3_2 = ConvBNR(channel, channel)
        self.conv3_3 = ConvBNR(channel, channel)
        self.conv1_1 = Conv1x1(channel, channel)
        self.getalpha = getAlpha(channel)

    def forward(self, feature_map):
        f1 = self.F1(feature_map)
        f2 = self.F2(f1 + feature_map)
        alpha = self.getalpha(torch.cat([f1, f2], dim=1))
        out = feature_map + f1 * alpha + f2 * (1 - alpha)

        f1_ef = self.conv3_1(f1 * out + f1)
        bk = 1 - out
        f2_ef = self.conv3_2(f2 * bk)

        fd = self.conv3_3(f1_ef - f2_ef)

        re = self.conv1_1(f1_ef + fd)

        return re

    def initialize(self):
        weight_init(self)


class CFEM(nn.Module):
    def __init__(self, channel):
        super(CFEM, self).__init__()
        self.conv1_1 = Conv1x1(channel, channel)
        self.conv3_1 = ConvBNR(channel // 4, channel // 4, 3)
        self.conv3_2 = ConvBNR(channel // 4, channel // 4, 3)
        self.conv3_3 = ConvBNR(channel // 4, channel // 4, 3)
        self.conv3_4 = ConvBNR(channel // 4, channel // 4, 3)

        self.adf0 = ADF(channel // 4)
        self.adf1 = ADF(channel // 4)
        self.adf2 = ADF(channel // 4)
        self.adf3 = ADF(channel // 4)

    def forward(self, x):
        xc = torch.chunk(x, 4, dim=1)
        x0 = self.conv3_1(xc[0] + xc[1] + xc[2] + xc[3])
        ad0 = self.adf0(x0)

        x1 = self.conv3_2(xc[1] + xc[2] + xc[3] + ad0)
        ad1 = self.adf1(x1)

        x2 = self.conv3_3(xc[2] + xc[3] + ad1)
        ad2 = self.adf2(x2)

        x3 = self.conv3_4(xc[3] + ad2)
        ad3 = self.adf3(x3)

        re = self.conv1_1(torch.cat((ad0, ad1, ad2, ad3), dim=1))

        return re

    def initialize(self):
        weight_init(self)

class DSC3k_CFEM(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                CFEM(c_)
                for _ in range(n)
            )
        )

class DSC3k2_CFEM(C2f):
    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_CFEM(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList(CFEM(self.c)for _ in range(n))

class HyperACE_CFEM(nn.Module):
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
        self.att =  CFEM(c2)

    def forward(self, X):
        x = self.fuse(X)
        y = list(self.cv1(x).chunk(3, 1))
        out1 = self.branch1(y[1])
        out2 = self.branch2(y[1])
        y.extend(m(y[-1]) for m in self.m)
        y[1] = out1
        y.append(out2)
        return self.att(self.cv2(torch.cat(y, 1)))