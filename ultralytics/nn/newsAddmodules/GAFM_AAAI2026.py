import torch
import torch.nn as nn
import torch.nn.functional as F
__all__ = ['GAFM']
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
class CAM(nn.Module):
    def __init__(self, channel):
        super(CAM, self).__init__()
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
class GAFM(nn.Module):
    def __init__(self, channel):
        super(GAFM, self).__init__()

        self.conv3_1 = ConvBNR(channel, channel)
        self.conv3_2 = ConvBNR(channel * 2, channel)
        self.conv3_3 = ConvBNR(channel * 2, channel)
        self.ca = CAM(channel)

    def forward(self, data):
        low, high = data
        if low.size()[2:] != high.size()[2:]:
            high = F.interpolate(high, size=low.size()[2:], mode='bilinear', align_corners=False)

        lh = self.conv3_1(low + high)

        hight_ef = self.conv3_2(torch.cat((lh, high), dim=1))

        out_ad = self.ca(hight_ef)

        out = self.conv3_3(torch.cat((lh, out_ad), dim=1))

        return out

    def initialize(self):
        weight_init(self)



