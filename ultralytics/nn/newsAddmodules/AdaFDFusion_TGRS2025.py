import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv

__all__ = ['AdaFDFusion_Pro']

class AdaFDFusion_Pro(nn.Module):
    """
    🌟 军工级修复与提纯版：AdaFDFusion_Pro (专职替换 ASSF)
    1. 彻底修复原版动态卷积 batch_size [0] 的梯度污染死穴！
    2. 坚决剔除 7x7 大核，用无参 Unsharp Masking 提取纯净高频。
    3. 参数用在刀刃上：保留一定的卷积容量来充分融合，助推 mAP50 突破 30%！
    """
    def __init__(self, ch):
        super().__init__()
        c1, c2 = ch[0], ch[1]  # 接收来自 task.py 的深浅两层通道
        self.c_out = c1        # 输出对齐深层，不给下游添堵
        
        # 空间平滑池化 (用于提取低频)
        self.lp_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        
        # 高频门控 (提取浅层高频极值，点亮深层语义)
        self.hp_gate = nn.Sequential(
            Conv(c2, c2, k=3, g=c2), # 保护高频的深度可分离卷积
            Conv(c2, c1 // 2, k=1),
            Conv(c1 // 2, c1, k=1),
            nn.Sigmoid()
        )
        
        # 低频门控 (提取深层语义轮廓，压制浅层底噪)
        self.lp_gate = nn.Sequential(
            nn.AdaptiveMaxPool2d(1), # 死守极值响应
            Conv(c1, c2 // 2, k=1),
            Conv(c2 // 2, c2, k=1),
            nn.Sigmoid()
        )
        
        # 满血特征融合层 (花点参数提升精度)
        self.fusion = nn.Sequential(
            Conv(c1 + c2, self.c_out, k=1), 
            Conv(self.c_out, self.c_out, k=3, g=4) # 3x3组卷积，增强局部特征交叉，提点利器！
        )

    def forward(self, x):
        x1, x2 = x[0], x[1] # x1:深层语义, x2:浅层细节
        
        if x1.shape[2:] != x2.shape[2:]:
            x2 = F.interpolate(x2, size=x1.shape[2:], mode='bilinear', align_corners=False)
            
        # 物理频域解耦 (0参数提取)
        x1_lp = self.lp_pool(x1) # 深层低频
        x2_lp = self.lp_pool(x2)
        x2_hp = x2 - x2_lp       # 浅层高频 (原图减去平滑图)
        
        # 交叉引导
        x1_refined = x1 * self.hp_gate(x2_hp) # 高频极值点亮语义目标
        x2_refined = x2 * self.lp_gate(x1_lp) # 语义抑制背景细节
        
        return self.fusion(torch.cat([x1_refined, x2_refined], dim=1))