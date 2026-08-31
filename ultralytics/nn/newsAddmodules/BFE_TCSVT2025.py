import torch
import torch.nn as nn
import torch.nn.functional as F

__all__=['BFEFusion']
class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bn=True, relu=True):
        super().__init__()
        if bn:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=True)
        self.bn = nn.BatchNorm2d(out_channels) if bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class RFB(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, 3, padding=1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, 3, padding=1),
            BasicConv2d(out_channels, out_channels, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, 3, padding=1),
            BasicConv2d(out_channels, out_channels, 3, padding=5, dilation=5)
        )
        self.conv_cat = BasicConv2d(3 * out_channels, out_channels, 3, padding=1)
        self.conv_res = BasicConv2d(in_channels, out_channels, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2), 1))
        x = F.relu(x_cat + self.conv_res(x), inplace=True)
        return x


class BFEFusion(nn.Module):
    def __init__(self, in_channels, scale=1):
        super(BFEFusion, self).__init__()
        mid_channels =in_channels
        self.mid_channels = in_channels
        self.scale = scale
        self.fself = BasicConv2d(in_channels, mid_channels, 1, bn=False, relu=False)
        self.fx = nn.Linear(in_channels, mid_channels)
        self.fy = nn.Linear(in_channels, mid_channels)
        self.spatial_conv = BasicConv2d(2, 1, 7, padding=3, bn=False, relu=False)

    def forward(self, data):
        x, y= data
        batch_size = x.size(0)
        fself = self.fself(x).view(batch_size, self.mid_channels, -1)
        fx = self.fx(x.mean(dim=(2, 3))).view(batch_size, self.mid_channels, -1)        # (B, C, 1)  query
        fy = self.fy(y.mean(dim=(2, 3))).view(batch_size, self.mid_channels, -1)        # (B, C, 1)  key
        fy = fy.permute(0, 2, 1).contiguous()
        sim_map = torch.bmm(fx, fy)
        sim_map_div_C = torch.max(sim_map, -1, keepdim=True)[0].expand_as(sim_map) - sim_map
        sim_map_div_C = F.softmax(sim_map_div_C, dim=-1)
        fout = torch.bmm(sim_map_div_C, fself)
        fout = fout.view(batch_size, self.mid_channels, *x.size()[2:])
        if self.scale < 1:
            y = F.interpolate(y, scale_factor=self.scale, mode='bilinear', align_corners=False)
        spatial_map = torch.cat([torch.mean(x, 1).unsqueeze(1), torch.mean(y, 1).unsqueeze(1)], 1)
        spatial_map = self.spatial_conv(spatial_map)
        spatial_map = torch.sigmoid(spatial_map)
        return fout + fout * spatial_map

