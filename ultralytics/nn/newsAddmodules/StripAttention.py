import torch
import torch.nn as nn

__all__ = ['StripAttention']

class StripAttention(nn.Module):
    """
    纯净版 Strip Attention (十字条状特征提纯)
    提取自 StripConv，专治无人机俯视下的细长目标(车队、行人)，极大过滤背景噪声。
    """
    # 🌟 军师防弹补丁：兼容 YOLO 的 c1, c2, *args 传参机制
    def __init__(self, c1, c2=None, k1=1, k2=19, *args, **kwargs):
        super().__init__()
        dim = c1
        
        self.proj_1 = nn.Conv2d(dim, dim, 1)
        self.activation = nn.GELU()
        
        # 1. 局部基础特征感知 (5x5 DepthWise)
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        
        # 2. 🌟 核心：极轻量十字条状大感受野 (1x19 + 19x1)
        self.conv_spatial1 = nn.Conv2d(dim, dim, kernel_size=(k1, k2), stride=1, padding=(0, k2//2), groups=dim)
        self.conv_spatial2 = nn.Conv2d(dim, dim, kernel_size=(k2, k1), stride=1, padding=(k2//2, 0), groups=dim)

        # 3. 通道间信息聚合
        self.conv1 = nn.Conv2d(dim, dim, 1)
        
        self.proj_2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        shortcut = x.clone()
        
        x_proj = self.proj_1(x)
        x_proj = self.activation(x_proj)
        
        # 纯净的串联特征流，无任何张量重排，速度极快！
        attn = self.conv0(x_proj)
        attn = self.conv_spatial1(attn)
        attn = self.conv_spatial2(attn)
        attn = self.conv1(attn)

        # 作为空间门控注意力权重乘回特征
        out = self.proj_2(x_proj * attn)
        
        return out + shortcut