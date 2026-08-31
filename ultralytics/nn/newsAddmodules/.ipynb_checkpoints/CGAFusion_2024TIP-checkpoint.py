import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['CGAFusion']

class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        # 去掉 reflect padding，提高后续部署的兼容性
        self.sa = nn.Conv2d(2, 1, 7, padding=3, bias=True)

    def forward(self, x):
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x2 = torch.cat([x_avg, x_max], dim=1)
        sattn = self.sa(x2)
        return sattn

class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super(ChannelAttention, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        hidden_dim = max(1, dim // reduction)
        self.ca = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, 1, padding=0, bias=True),
        )

    def forward(self, x):
        x_gap = self.gap(x)
        cattn = self.ca(x_gap)
        return cattn

class PixelAttention(nn.Module):
    def __init__(self, dim):
        super(PixelAttention, self).__init__()
        self.pa2 = nn.Conv2d(2 * dim, dim, 7, padding=3, groups=dim, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, pattn1):
        B, C, H, W = x.shape
        # 🚀 军师修复：剔除 einops 依赖，使用原生 stack 和 view 高效实现通道交错重排
        x2 = torch.stack([x, pattn1], dim=2).view(B, C * 2, H, W)
        pattn2 = self.pa2(x2)
        return self.sigmoid(pattn2)

class CGAFusion(nn.Module):
    # 🌟 增加 *args, **kwargs 吸收 task.py 传来的多余参数，永不报错！
    def __init__(self, dim, reduction=8, *args, **kwargs):
        super(CGAFusion, self).__init__()
        self.sa = SpatialAttention()
        self.ca = ChannelAttention(dim, reduction)
        self.pa = PixelAttention(dim)
        self.conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, data):
        # 完美适配 YOLO 的列表输入格式
        x, y = data[0], data[1]
        
        # 防止极端情况下由于下采样带来的 1 像素尺寸偏差
        if x.shape[2:] != y.shape[2:]:
            x = F.interpolate(x, size=y.shape[2:], mode='bilinear', align_corners=False)
            
        initial = x + y
        cattn = self.ca(initial)
        sattn = self.sa(initial)
        pattn1 = sattn + cattn
        pattn2 = self.sigmoid(self.pa(initial, pattn1))
        result = initial + pattn2 * x + (1 - pattn2) * y
        result = self.conv(result)
        return result