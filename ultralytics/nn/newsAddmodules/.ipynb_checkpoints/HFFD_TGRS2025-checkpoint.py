import torch
import torch.nn as nn
__all__ = ['HFFD']
def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p
class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAttiton(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAttiton, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out
class CBR(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU()
        # self.act = self.default_act if ahaoct is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

    def forward_fuse(self, x):
        return self.act(self.conv(x))

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        res = x
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out) * res

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x_source = x
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x) * x_source

class HFFD(nn.Module):
    def __init__(self, inchannel_encode,out_channel):
        super(HFFD, self).__init__()
        inchannel_hfe=inchannel_encode
        inchannel_decode=inchannel_encode
        self.conv1 = nn.Conv2d(inchannel_encode, out_channel, kernel_size=1, stride=1, bias=True)
        self.conv2 = nn.Conv2d(inchannel_hfe, out_channel, kernel_size=1, stride=1, bias=True)
        self.conv3 = nn.Conv2d(inchannel_decode, out_channel, kernel_size=1, stride=1, bias=True)

        self.conv4 = nn.Conv2d(out_channel * 2, out_channel, kernel_size=1, stride=1, bias=True)

        self.layer_conv1 = CBR(out_channel * 2, out_channel, 1)
        self.layer_conv2 = CBR(out_channel * 2, out_channel, 1)
        self.layer_conv3 = CBR(out_channel * 2, out_channel, 1)
        self.layer_conv4 = CBR(out_channel * 2, out_channel * 3, 1)

        # Dilation convolutions
        self.layer_dil1 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, dilation=1, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU()
        )
        self.layer_dil2 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=2, dilation=2, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU()
        )
        self.layer_dil3 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=5, dilation=5, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU()
        )
        # Concatenation and output layers
        self.layer_cat = nn.Sequential(
            nn.Conv2d(out_channel * 3, out_channel, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU()
        )
        self.layer_out = nn.Sequential(
            nn.Conv2d(out_channel * 3, out_channel, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU()
        )

    def forward(self,data):
        x_e, x_hfe, x_d = data
        x_e = self.conv1(x_e)
        x_hfe = self.conv2(x_hfe)
        x_d = self.conv3(x_d)

        x = torch.cat((x_e, x_d),dim=1)

        x1 = self.layer_conv1(x)
        x2 = self.layer_conv2(x)
        x3 = self.layer_conv3(x)
        x4 = self.layer_conv4(x)

        # Apply dilated convolutions
        x_dil3 = self.layer_dil3(x3)
        x_dil2 = self.layer_dil2(x2 + x_dil3)
        x_dil1 = self.layer_dil1(x1 + x_dil2)

        # Concatenate the dilated features
        x_cat = torch.cat((x_dil3, x_dil2, x_dil1), dim=1)

        # Pass through the final layers and output
        out = self.layer_out(x_cat + x4)
        out = self.conv4(torch.cat((out, x_hfe), dim=1))

        return out
