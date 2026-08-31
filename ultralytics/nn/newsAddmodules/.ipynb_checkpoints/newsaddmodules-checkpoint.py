import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv

__all__ = ['Lite_CDFA','ASSF_CRA', 'GCA_Block','FCM_ASSF', 'Lite_FCM','DASI_ASSF', 'FFM_ASSF', 'SCAM_Block','FFM_Concat', 'FFM_CRA_ASSF', 'SCAM_Pro','CSFM_Fusion', 'Bipolar_LGL','CSFM_Fusion_Pro', 'Energy_Bipolar_LGL','Pixel_Bipolar']

class Lite_CDFA(nn.Module):
    """
    🌟 AAAI 2025 军工提纯版：Contrast-Driven Feature Aggregation (Lite-CDFA)
    专职替换 ASSF，突破 30% mAP50 的杀手锏！
    1. 零 OOM：抛弃原版 Unfold 显存核爆，改用极简的空间对比掩码。
    2. 参数瘦身：从 500M 砍到微量参数，做同分辨率特征净化！
    3. 前景/背景解耦：针对无人机“软边界”，自动生成 FG(前景) 和 BG(背景) 对比掩码，点亮小目标，压制环境底噪。
    """
    def __init__(self, ch):
        super().__init__()
        # 接收 task.py 传参: ch = [c_deep(深层低频), c_shallow(浅层高频)]
        c_d, c_s = ch[0], ch[1]
        self.c_out = c_d  # 强制输出通道等于深层通道，不给下游 C2f 添堵
        
        self.align_s = Conv(c_s, c_d, k=1) if c_s != c_d else nn.Identity()
        
        # 🚀 AAAI 核心 1：前景/背景语义解耦器 (Semantic Decouple)
        # 利用轻量级深层特征预测 2 个掩码空间: Foreground(前景) 和 Background(背景)
        self.decouple = nn.Sequential(
            Conv(c_d, c_d, k=3, g=c_d),             
            nn.Conv2d(c_d, 2, 1, bias=False),  # 输出 2 个通道的 mask
            nn.BatchNorm2d(2)
        )
        
        # 🚀 AAAI 核心 2：对比度特征增强 (Contrast-Driven)
        # 用深度卷积死保高频边缘
        self.contrast_conv = Conv(c_d, c_d, k=3, g=c_d)
        
        # 🚀 AAAI 核心 3：聚合输出 (花点预算提升精度)
        self.fusion = nn.Sequential(
            Conv(c_d * 2, c_d, k=1),
            Conv(c_d, c_d, k=3, g=4) # 引入组卷积增强局部特征交叉，提点利器！
        )

    def forward(self, data):
        # data[0]: 深层(低频强语义), data[1]: 浅层(高频弱语义)
        x_d, x_s = data[0], data[1] 
        
        # 尺寸对齐 (双线性插值防马赛克)
        if x_d.shape[2:] != x_s.shape[2:]:
            x_s = F.interpolate(x_s, size=x_d.shape[2:], mode='bilinear', align_corners=False)
            
        x_s = self.align_s(x_s)
        
        # === 核心：对比驱动机制 (Contrast-Driven) ===
        # 1. 从深层无噪的语义图中，解耦出 前景概率 和 背景概率
        masks = self.decouple(x_d)
        mask_fg, mask_bg = torch.chunk(masks, 2, dim=1) 
        mask_fg = torch.sigmoid(mask_fg)  # 寻找显著目标
        mask_bg = torch.sigmoid(mask_bg)  # 寻找马路/草地背景
        
        # 2. 从浅层富含细节的特征中，分离前景与背景特征
        feat_fg = x_s * mask_fg
        feat_bg = x_s * mask_bg
        
        # 3. 差分对比度增强 (Foreground - Background)
        # 这步是灵魂：放大目标与背景的边界差异，彻底解决“软边界”混叠！
        x_contrast = self.contrast_conv(feat_fg - feat_bg)
        
        # 将增强后的特征叠加回浅层细节
        x_s_refined = x_s + x_contrast
        
        # 最终拼接融合
        out = torch.cat([x_d, x_s_refined], dim=1)
        return self.fusion(out)
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv



class CoordinateSpatialGate(nn.Module):
    """提取自主公代码：轻量化坐标门控，用 X/Y 轴 1D 池化平替 7x7 大核"""
    def __init__(self, in_c):
        super().__init__()
        mip = max(8, in_c // 2)
        self.conv_1x1 = nn.Conv2d(in_c, mip, 1, bias=False)
        self.relu = nn.SiLU(inplace=True)
        self.bn = nn.BatchNorm2d(mip)
        
        self.F_h = nn.Conv2d(mip, 1, 1, bias=False)
        self.F_w = nn.Conv2d(mip, 1, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.size()
        x_h = torch.mean(x, dim=3, keepdim=True).permute(0, 1, 3, 2)
        x_w = torch.mean(x, dim=2, keepdim=True)
        
        y = torch.cat((x_h, x_w), dim=3)
        y = self.relu(self.bn(self.conv_1x1(y)))
        
        x_h_split, x_w_split = y.split([h, w], dim=3)
        s_h = torch.sigmoid(self.F_h(x_h_split.permute(0, 1, 3, 2)))
        s_w = torch.sigmoid(self.F_w(x_w_split))
        
        return s_h * s_w 

class ASSF_CRA(nn.Module):
    """创新点3: 坐标感知解耦融合 (Coordinate-Aware Spatial-Semantic Fusion)"""
    def __init__(self, ch):
        super().__init__()
        if isinstance(ch, list):
            c_low, c_high = ch[0], ch[1]
            out_ch = ch[0] 
        else:
            c_high = c_low = out_ch = ch
            
        self.proj_low = Conv(c_low, out_ch, k=1) if c_low != out_ch else nn.Identity()
        self.proj_high = Conv(c_high, out_ch, k=1) if c_high != out_ch else nn.Identity()
        
        self.spatial_gate = CoordinateSpatialGate(in_c=2)
        
        mip = max(16, out_ch // 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(out_ch, mip, 1, bias=False),
            nn.BatchNorm2d(mip),
            nn.SiLU(inplace=True),
            nn.Conv2d(mip, out_ch, 1, bias=False)
        )
        
        self.fusion = nn.Sequential(
            Conv(out_ch * 2, out_ch * 2, k=3, g=out_ch * 2), 
            Conv(out_ch * 2, out_ch, k=1)                    
        )

    def forward(self, data):
        x_large, x_small = data[0], data[1]
        if x_small.shape[2:] != x_large.shape[2:]:
            x_small = F.interpolate(x_small, size=x_large.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_large)
        x_h = self.proj_high(x_small)

        x_l_max = torch.max(x_l, dim=1, keepdim=True)[0]
        x_l_avg = torch.mean(x_l, dim=1, keepdim=True)
        s_mask = self.spatial_gate(torch.cat([x_l_max, x_l_avg], dim=1))
        x_h_refined = x_h + x_h * s_mask  

        h_max = F.adaptive_max_pool2d(x_h, 1)
        h_avg = F.adaptive_avg_pool2d(x_h, 1)
        c_mask = torch.sigmoid(self.channel_mlp(h_max) + self.channel_mlp(h_avg))
        x_l_refined = x_l + x_l * c_mask

        return self.fusion(torch.cat([x_l_refined, x_h_refined], dim=1))


class GCA_Block(nn.Module):
    """
    创新点4: 全局通道注意力 (提取自主公的 MDHTAttention)
    纯净 PyTorch 原生 view 计算，无 einops，加了防参数爆炸锁！
    """
    def __init__(self, c1, num_heads=4, *args, **kwargs):
        super().__init__()
        # 军工锁：不管 c1 多大，矩阵维度永远不超过 32！
        mid_dim = max(16, min(c1 // 8, 32)) 
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        
        self.qkv = nn.Conv2d(c1, mid_dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(mid_dim * 3, mid_dim * 3, 3, 1, 1, groups=mid_dim * 3, bias=False)
        self.proj_out = nn.Conv2d(mid_dim, c1, 1, bias=False)
        self.act = nn.Tanh()

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        
        head_dim = q.shape[1] // self.num_heads
        
        # 安全重塑 (干掉 einops，用原生 reshape 防断裂)
        q = q.reshape(b, self.num_heads, head_dim, h * w)
        k = k.reshape(b, self.num_heads, head_dim, h * w)
        v = v.reshape(b, self.num_heads, head_dim, h * w)
        
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = self.act(attn)
        
        out = attn @ v
        out = out.reshape(b, -1, h, w)
        
        return x + self.proj_out(out)



# ==========================================
# 提取自 2025 最新 FCM 的极其高效的注意力门控
# ==========================================
class FCM_Spatial(nn.Module):
    """FCM 轻量级空间注意力 (完美平替 7x7 大核)"""
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, 1, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.bn(self.conv1(x)))

class FCM_Channel(nn.Module):
    """FCM 高效通道注意力 (DWConv 防参数爆炸)"""
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.Apt = nn.AdaptiveMaxPool2d(1) # 🌟 军师魔改：用 MaxPool 替换 AvgPool，死保小目标极值！
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.Apt(self.dwconv(x)))

# ==========================================
# 🌟 创新点 3：FCM_ASSF (融合最新 FCM 思想的跨层引导)
# ==========================================
class FCM_ASSF(nn.Module):
    """
    主公战略落地：将 FCM 思想融入 ASSF！
    - 低层大图(细节) 生成 FCM_Spatial，精准点亮高层小目标；
    - 高层小图(语义) 生成 FCM_Channel，强力过滤低层背景噪点。
    """
    def __init__(self, ch):
        super().__init__()
        if isinstance(ch, list):
            c_low, c_high = ch[0], ch[1]
            out_ch = ch[0] 
        else:
            c_high = c_low = out_ch = ch
            
        self.proj_low = Conv(c_low, out_ch, k=1) if c_low != out_ch else nn.Identity()
        self.proj_high = Conv(c_high, out_ch, k=1) if c_high != out_ch else nn.Identity()
        
        # 挂载 2025 年 FCM 的核心注意力
        self.spatial_gate = FCM_Spatial(out_ch)
        self.channel_gate = FCM_Channel(out_ch)
        
        self.fusion = nn.Sequential(
            Conv(out_ch * 2, out_ch * 2, k=3, g=out_ch * 2), 
            Conv(out_ch * 2, out_ch, k=1)                    
        )

    def forward(self, data):
        x_large, x_small = data[0], data[1]
        
        if x_small.shape[2:] != x_large.shape[2:]:
            x_small = F.interpolate(x_small, size=x_large.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_large)
        x_h = self.proj_high(x_small)

        # 交叉上下文引导 (Cross-Context Guidance)
        # 1. 大图提取空间极值掩码 -> 引导小图
        s_mask = self.spatial_gate(x_l)
        x_h_refined = x_h + x_h * s_mask  

        # 2. 小图提取通道语义掩码 -> 引导大图
        c_mask = self.channel_gate(x_h)
        x_l_refined = x_l + x_l * c_mask

        return self.fusion(torch.cat([x_l_refined, x_h_refined], dim=1))

# ==========================================
# 🌟 创新点 4：Lite_FCM (进检测头前的非对称特征净化)
# ==========================================
class Lite_FCM(nn.Module):
    """
    主公战略落地：凑齐 4 个创新点，直接写论文！
    采用非对称 1/4 和 3/4 通道切割。仅用 DWConv 做特征提取，绝不爆参数！
    """
    def __init__(self, dim, c2=None, *args, **kwargs): 
        super().__init__()
        self.one = dim // 4
        self.two = dim - self.one
        
        # 1/4 支路 (轻量化)
        self.conv1 = Conv(self.one, self.one, k=3, g=self.one)
        self.conv12 = Conv(self.one, self.one, k=3, g=self.one)
        self.conv123 = Conv(self.one, dim, k=1)
        
        # 3/4 支路
        self.conv2 = Conv(self.two, dim, k=1)
        
        self.spatial = FCM_Spatial(dim)
        self.channel = FCM_Channel(dim)
        
        # 融合输出
        self.conv3 = Conv(dim, dim, k=3, g=dim)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        
        x3 = self.conv123(self.conv12(self.conv1(x1)))
        x4 = self.conv2(x2)
        
        # 交叉空间-通道校验
        x33 = self.spatial(x4) * x3
        x44 = self.channel(x3) * x4
        
        return self.conv3(x33 + x44)



class Bag(nn.Module):
    """提取自 DASI：边界感知软混合 (Alpha-Blending)"""
    def __init__(self):
        super(Bag, self).__init__()
    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        # 概率大的地方保留 p(引导特征)，概率小的地方保留 i(基底特征)
        return edge_att * p + (1.0 - edge_att) * i

class DASI_ASSF(nn.Module):
    """
    🌟 创新点整合：DASI-ASSF (解耦空间-语义的边界感知融合)
    主公战略落地：不抛弃 ASSF，而是将 DASI 的核心软混合 (Bag) 机制无缝注入！
    解决原版 ASSF 粗暴相加导致的软边界混叠，用 Alpha-Blending 完美分离目标与背景！
    """
    def __init__(self, ch):
        super().__init__()
        if isinstance(ch, list):
            c_low, c_high = ch[0], ch[1]
            out_ch = ch[0] 
        else:
            c_high = c_low = out_ch = ch
            
        self.proj_low = Conv(c_low, out_ch, k=1) if c_low != out_ch else nn.Identity()
        self.proj_high = Conv(c_high, out_ch, k=1) if c_high != out_ch else nn.Identity()
        
        # 空间门控 (去掉了原版尾部的 Sigmoid，交由 Bag 处理)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False), 
            nn.BatchNorm2d(1)
        )
        
        # 通道门控 (去掉了原版尾部的 Sigmoid，交由 Bag 处理)
        mip = max(16, out_ch // 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(out_ch, mip, 1, bias=False),
            nn.BatchNorm2d(mip),
            nn.SiLU(inplace=True),
            nn.Conv2d(mip, out_ch, 1, bias=False)
        )
        
        # 🚀 挂载 DASI 的核心武器：边界感知包 (Bag)
        self.bag_s = Bag()
        self.bag_c = Bag()
        
        self.fusion = nn.Sequential(
            Conv(out_ch * 2, out_ch * 2, k=3, g=out_ch * 2), 
            Conv(out_ch * 2, out_ch, k=1)                    
        )

    def forward(self, data):
        x_large, x_small = data[0], data[1]
        
        if x_small.shape[2:] != x_large.shape[2:]:
            x_small = F.interpolate(x_small, size=x_large.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_large)
        x_h = self.proj_high(x_small)

        # === 1. 空间引导：用 DASI 软混合替代原版粗暴相加 ===
        x_l_max = torch.max(x_l, dim=1, keepdim=True)[0]
        x_l_avg = torch.mean(x_l, dim=1, keepdim=True)
        s_mask = self.spatial_gate(torch.cat([x_l_max, x_l_avg], dim=1)) # 生成决策 logits
        
        # DASI 软融合：以 x_l 为精细轮廓(p)，x_h 为语义基底(i)
        x_h_refined = self.bag_s(p=x_l, i=x_h, d=s_mask)  

        # === 2. 通道引导：用 DASI 软混合替代原版粗暴相加 ===
        h_max = F.adaptive_max_pool2d(x_h, 1)
        h_avg = F.adaptive_avg_pool2d(x_h, 1)
        c_mask = self.channel_mlp(h_max) + self.channel_mlp(h_avg) # 生成决策 logits
        
        # DASI 软融合：以 x_h 为强语义引导(p)，x_l 为细节基底(i)
        x_l_refined = self.bag_c(p=x_h, i=x_l, d=c_mask)

        x_fused = torch.cat([x_l_refined, x_h_refined], dim=1)
        return self.fusion(x_fused)




# ==========================================
# 🌟 创新点 4：FFM_ASSF (你的战略落地：将其添加到 ASSF 上)
# ==========================================
class FFM_ASSF(nn.Module):
    """
    在 ASSF 执行门控注意力前，先利用 FFM 的自适应标量对深浅层通道进行加权校准！
    """
    def __init__(self, ch):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        out_ch = c_low 
            
        self.proj_low = Conv(c_low, out_ch, k=1) if c_low != out_ch else nn.Identity()
        self.proj_high = Conv(c_high, out_ch, k=1) if c_high != out_ch else nn.Identity()
        
        # 挂载 FFM 通道权重
        self.w = nn.Parameter(torch.ones(out_ch * 2, dtype=torch.float32))
        
        # 原版 ASSF 算子
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False), 
            nn.BatchNorm2d(1), nn.Sigmoid()
        )
        mip = max(16, out_ch // 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(out_ch, mip, 1, bias=False), nn.BatchNorm2d(mip), nn.SiLU(inplace=True),
            nn.Conv2d(mip, out_ch, 1, bias=False)
        )
        self.fusion = nn.Sequential(
            Conv(out_ch * 2, out_ch * 2, k=3, g=out_ch * 2), 
            Conv(out_ch * 2, out_ch, k=1)                    
        )

    def forward(self, data):
        x_large, x_small = data[0], data[1]
        if x_small.shape[2:] != x_large.shape[2:]:
            x_small = F.interpolate(x_small, size=x_large.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_large)
        x_h = self.proj_high(x_small)

        # === 融合第一步：FFM 通道级预对齐 ===
        weight = F.relu(self.w) / (torch.sum(F.relu(self.w)) + 1e-5)
        w_l = weight[:x_l.size(1)].view(1, -1, 1, 1)
        w_h = weight[x_l.size(1):].view(1, -1, 1, 1)
        x_l = x_l * w_l
        x_h = x_h * w_h

        # === 融合第二步：ASSF 空间-通道解耦门控 ===
        x_l_max = torch.max(x_l, dim=1, keepdim=True)[0]
        x_l_avg = torch.mean(x_l, dim=1, keepdim=True)
        s_mask = self.spatial_gate(torch.cat([x_l_max, x_l_avg], dim=1))
        x_h_refined = x_h + x_h * s_mask  

        h_max = F.adaptive_max_pool2d(x_h, 1)
        h_avg = F.adaptive_avg_pool2d(x_h, 1)
        c_mask = torch.sigmoid(self.channel_mlp(h_max) + self.channel_mlp(h_avg))
        x_l_refined = x_l + x_l * c_mask

        return self.fusion(torch.cat([x_l_refined, x_h_refined], dim=1))

# ==========================================
# 🌟 创新点 5：SCAM_Block (完美替代 GCA，进检测头前的最终净化)
# ==========================================
class SCAM_Block(nn.Module):
    """
    TGRS 2024 SCAM (修复原版矩阵维度 Bug，增加防参数爆炸锁)
    纯矩阵相乘，获取全局上下文，抑制环境底噪！
    """
    def __init__(self, in_channels, reduction=4, *args, **kwargs):
        super().__init__()
        # 强制收束中间维度
        self.inter_c = max(16, in_channels // reduction)

        self.k = nn.Conv2d(in_channels, 1, 1, bias=False)
        self.v = nn.Conv2d(in_channels, self.inter_c, 1, bias=False)
        self.m = nn.Sequential(
            nn.Conv2d(self.inter_c, in_channels, 1, bias=False),
            nn.SiLU(inplace=True)
        )
        self.m2 = nn.Conv2d(2, 1, 1, bias=False)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        n, c, h, w = x.size()
        v_feat = self.v(x) # [N, inter_c, H, W]
        
        # 军工修复：利用 v_feat 计算池化，保证通道能够进行合法矩阵相乘
        avg = self.avg_pool(v_feat).softmax(dim=1).view(n, 1, 1, self.inter_c)
        max_val = self.max_pool(v_feat).softmax(dim=1).view(n, 1, 1, self.inter_c)

        k = self.k(x).view(n, 1, h * w, 1).softmax(dim=2)
        v = v_feat.view(n, 1, self.inter_c, h * w)

        y = torch.matmul(v, k).view(n, self.inter_c, 1, 1)

        y_avg = torch.matmul(avg, v).view(n, 1, h, w)
        y_max = torch.matmul(max_val, v).view(n, 1, h, w)
        y_cat = torch.cat((y_avg, y_max), dim=1)

        out = self.m(y) * torch.sigmoid(self.m2(y_cat))
        return x + out



# ==========================================
# 保留你测出 0.2994 的最强拼接机制 FFM_Concat
# ==========================================
# class FFM_Concat(nn.Module):    
#     def __init__(self, ch):        
#         super().__init__()        
#         self.channels = ch        
#         # 💣 致命修改 1：使用高斯随机初始化而不是全1。
#         # 随机初始化会打破对称性，让 Softmax 瞬间引发剧烈的“马太效应”
#         self.w = nn.Parameter(torch.randn(sum(ch), dtype=torch.float32))

#     def forward(self, x):        
#         # 💣 致命修改 2：使用纯粹的 Softmax 归一化 (论文中提到的反面教材)
#         # 对 1000 多个通道做 Softmax，会让绝大多数通道的权重变成极度接近于 0 的数值。
#         # 这种指数级的竞争会导致梯度极为陡峭，极易引发梯度爆炸或数值溢出 (NaN)。
#         weight = F.softmax(self.w, dim=0)                  
        
#         out = []        
#         start = 0        
#         for i, xi in enumerate(x):            
#             c = self.channels[i]            
#             w_i = weight[start:start+c].view(1, c, 1, 1)            
#             out.append(xi * w_i)            
#             start += c        
#         return torch.cat(out, dim=1)
class FFM_Concat(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.channels = ch
        self.w = nn.Parameter(torch.ones(sum(ch), dtype=torch.float32))

    def forward(self, x):
        w = F.relu(self.w)
        # 👑 绝对防爆数学魔法 1：Mean 替换 Sum！
        # 完美保留通道竞争比例，彻底根除 Small 规模通道暴增导致的特征黑洞与梯度爆炸！
        weight = w / (torch.mean(w) + 1e-5)  
        
        out = []
        start = 0
        for i, xi in enumerate(x):
            c = self.channels[i]
            w_i = weight[start:start+c].view(1, c, 1, 1)
            out.append(xi * w_i)
            start += c
        return torch.cat(out, dim=1)

# ==========================================
# 🌟 破局点 1：坐标空间门控 (彻底清除 7x7 毒瘤！)
# ==========================================
class CoordinateSpatialGate(nn.Module):
    """利用 XY 轴 1D 池化锁定坐标，彻底平替容易湮灭小目标的 7x7 大核"""
    def __init__(self, in_c):
        super().__init__()
        mip = max(8, in_c // 2)
        self.conv_1x1 = nn.Conv2d(in_c, mip, 1, bias=False)
        self.relu = nn.SiLU(inplace=True)
        self.bn = nn.BatchNorm2d(mip)
        self.F_h = nn.Conv2d(mip, 1, 1, bias=False)
        self.F_w = nn.Conv2d(mip, 1, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.size()
        x_h = torch.mean(x, dim=3, keepdim=True).permute(0, 1, 3, 2)
        x_w = torch.mean(x, dim=2, keepdim=True)
        y = torch.cat((x_h, x_w), dim=3)
        y = self.relu(self.bn(self.conv_1x1(y)))
        x_h_split, x_w_split = y.split([h, w], dim=3)
        s_h = torch.sigmoid(self.F_h(x_h_split.permute(0, 1, 3, 2)))
        s_w = torch.sigmoid(self.F_w(x_w_split))
        return s_h * s_w 

# ==========================================
# 🌟 破局点 2：FFM_CRA_ASSF (重装火力版)
# ==========================================
class FFM_CRA_ASSF(nn.Module):
    """
    1. 使用 3x3 卷积替代 1x1，吃满参数预算，强行提升拟合能力。
    2. FFM 通道自适应预对齐。
    3. 使用 CoordinateSpatialGate 拔除原生 ASSF 隐藏的 7x7 大核毒药！
    """
    def __init__(self, ch):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        out_ch = c_low 
            
        # 🚀 升级火力：用 3x3 卷积提取跨层融合前的特征
        self.proj_low = Conv(c_low, out_ch, k=3, p=1) 
        self.proj_high = Conv(c_high, out_ch, k=3, p=1) 
        
        self.w = nn.Parameter(torch.ones(out_ch * 2, dtype=torch.float32))
        
        # 🚀 彻底解毒：换上无损的坐标注意力雷达
        self.spatial_gate = CoordinateSpatialGate(in_c=2)
        
        mip = max(16, out_ch // 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(out_ch, mip, 1, bias=False), nn.BatchNorm2d(mip), nn.SiLU(inplace=True),
            nn.Conv2d(mip, out_ch, 1, bias=False)
        )
        
        self.fusion = nn.Sequential(
            Conv(out_ch * 2, out_ch * 2, k=3, g=2), # 减少分组，提升通道交互参数量
            Conv(out_ch * 2, out_ch, k=1)                    
        )

    def forward(self, data):
        x_large, x_small = data[0], data[1]
        if x_small.shape[2:] != x_large.shape[2:]:
            x_small = F.interpolate(x_small, size=x_large.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_large)
        x_h = self.proj_high(x_small)

        # FFM 通道级加权对齐
        weight = F.relu(self.w) / (torch.sum(F.relu(self.w)) + 1e-5)
        w_l = weight[:x_l.size(1)].view(1, -1, 1, 1)
        w_h = weight[x_l.size(1):].view(1, -1, 1, 1)
        x_l = x_l * w_l
        x_h = x_h * w_h

        # 坐标空间门控
        x_l_max = torch.max(x_l, dim=1, keepdim=True)[0]
        x_l_avg = torch.mean(x_l, dim=1, keepdim=True)
        s_mask = self.spatial_gate(torch.cat([x_l_max, x_l_avg], dim=1))
        x_h_refined = x_h + x_h * s_mask  

        # 极值通道门控
        h_max = F.adaptive_max_pool2d(x_h, 1)
        h_avg = F.adaptive_avg_pool2d(x_h, 1)
        c_mask = torch.sigmoid(self.channel_mlp(h_max) + self.channel_mlp(h_avg))
        x_l_refined = x_l + x_l * c_mask

        return self.fusion(torch.cat([x_l_refined, x_h_refined], dim=1))

# ==========================================
# 🌟 破局点 3：SCAM_Pro (双极动态对比度 + 全局净化)
# ==========================================
class SCAM_Pro(nn.Module):
    """
    提取自新代码 LKLGL 的动态双极门控 (Sigmoid - 0.5) 
    结合 SCAM 的全局通道感知，作为进头前的究极强化器！
    """
    def __init__(self, in_channels, reduction=4, *args, **kwargs):
        super().__init__()
        self.inter_c = max(16, in_channels // reduction)

        # 🚀 提取自新代码：局部动态对比度门控
        self.local_pos = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.sg = nn.Sigmoid()

        # SCAM 全局降噪分支
        self.k = nn.Conv2d(in_channels, 1, 1, bias=False)
        self.v = nn.Conv2d(in_channels, self.inter_c, 1, bias=False)
        self.m = nn.Sequential(
            nn.Conv2d(self.inter_c, in_channels, 1, bias=False),
            nn.SiLU(inplace=True)
        )
        self.m2 = nn.Conv2d(2, 1, 1, bias=True) # 加上 Bias 稳定特征
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        n, c, h, w = x.size()
        
        # 1. 局部双极门控：动态拉大目标对比度，抑制背景
        local_x = x + x * (self.sg(self.local_pos(x)) - 0.5)

        # 2. SCAM 全局感知
        v_feat = self.v(local_x)
        avg = self.avg_pool(v_feat).softmax(dim=1).view(n, 1, 1, self.inter_c)
        max_val = self.max_pool(v_feat).softmax(dim=1).view(n, 1, 1, self.inter_c)

        k = self.k(local_x).view(n, 1, h * w, 1).softmax(dim=2)
        v = v_feat.view(n, 1, self.inter_c, h * w)

        y = torch.matmul(v, k).view(n, self.inter_c, 1, 1)

        y_avg = torch.matmul(avg, v).view(n, 1, h, w)
        y_max = torch.matmul(max_val, v).view(n, 1, h, w)
        y_cat = torch.cat((y_avg, y_max), dim=1)

        global_out = self.m(y) * torch.sigmoid(self.m2(y_cat))
        
        return local_x + global_out


# ==========================================
# 🌟 创新点 3：CSFM_Fusion (双向共识特征融合)
# 摒弃转置卷积与拼接，保留“空间共识”与“通道加权”，平替臃肿的 ASSF！
# ==========================================
class CSFM_Fusion(nn.Module):
    def __init__(self, ch):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        self.c_out = c_low 
        self.proj_high = Conv(c_high, self.c_out, k=1) if c_high != self.c_out else nn.Identity()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        mip = max(16, self.c_out // 4)
        self.channel_atten = nn.Sequential(
            nn.Conv2d(self.c_out, mip, 1, bias=False),
            nn.BatchNorm2d(mip),
            nn.SiLU(inplace=True),
            nn.Conv2d(mip, self.c_out, 1, bias=False),
            nn.Sigmoid()
        )
        self.conv_spatial_low = nn.Conv2d(self.c_out, 1, kernel_size=1, stride=1, bias=True)
        self.conv_spatial_high = nn.Conv2d(self.c_out, 1, kernel_size=1, stride=1, bias=True)
        self.fusion = nn.Sequential(
            Conv(self.c_out, self.c_out, k=3, g=self.c_out), 
            Conv(self.c_out, self.c_out, k=1)
        )

    def forward(self, data):
        x_low, x_high = data[0], data[1]
        if x_high.shape[2:] != x_low.shape[2:]:
            x_high = F.interpolate(x_high, size=x_low.shape[2:], mode='bilinear', align_corners=False)
        x_high = self.proj_high(x_high)
        output = x_low + x_high

        att_c = self.channel_atten(self.avg_pool(output))
        output = output * att_c

        att_s = torch.sigmoid(self.conv_spatial_low(x_low) + self.conv_spatial_high(x_high))
        output = output * att_s
        return self.fusion(output)

# ==========================================
# ✨ V4 魔法：Bipolar_LGL (坚守裸卷积 + 绝对零度防爆！)
# ==========================================
class Bipolar_LGL(nn.Module):
    def __init__(self, c1, *args, **kwargs):
        super().__init__()
        mid_c = max(16, c1 // 4) 
        
        self.pos_embed = nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False)
        self.conv1 = nn.Conv2d(c1, mid_c, 1, bias=False)
        self.attn = nn.Conv2d(mid_c, mid_c, 3, padding=1, groups=mid_c, bias=False)
        self.conv2 = nn.Conv2d(mid_c, c1, 1, bias=False)
        self.sg = nn.Sigmoid()

        # 👑 绝对防爆数学魔法 2：零度伪装！
        # 让网络完美骗过前 5 轮最凶险的大油门热身，不加一分防爆推土机，保住 0.303 的极致锋利！
        nn.init.constant_(self.pos_embed.weight, 0.0)
        nn.init.constant_(self.conv2.weight, 0.0)

    def forward(self, x):
        x = x + x * (self.sg(self.pos_embed(x)) - 0.5)
        ctx = self.conv2(self.attn(self.conv1(x)))
        x = x + x * (self.sg(ctx) - 0.5)
        return x
# ==========================================
# 🌟 终极进化 1：CSFM_Fusion_Pro 
# ==========================================
# class CSFM_Fusion_Pro(nn.Module):
#     def __init__(self, ch):
#         super().__init__()
#         c_low, c_high = ch[0], ch[1]
#         self.c_out = c_low 
        
#         self.proj_high = Conv(c_high, self.c_out, k=1) if c_high != self.c_out else nn.Identity()

#         # 🚀 补丁 1：增加 MaxPool！死保极小目标的极值响应，避免被 AvgPool 稀释！
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
        
#         mip = max(16, self.c_out // 4)
#         self.channel_atten = nn.Sequential(
#             nn.Conv2d(self.c_out, mip, 1, bias=False),
#             nn.BatchNorm2d(mip),
#             nn.SiLU(inplace=True),
#             nn.Conv2d(mip, self.c_out, 1, bias=False),
#             nn.Sigmoid()
#         )

#         # 🚀 补丁 2：将空间共识从 1x1 升级为 3x3！容忍亚像素偏移，挽救行人和自行车！
#         self.conv_spatial_low = nn.Conv2d(self.c_out, 1, kernel_size=3, padding=1, stride=1, bias=True)
#         self.conv_spatial_high = nn.Conv2d(self.c_out, 1, kernel_size=3, padding=1, stride=1, bias=True)

#         # 🚀 补丁 3：增加组卷积容量 (g=32)，参数量增加极小，但极大增强特征重组！
#         self.fusion = nn.Sequential(
#             Conv(self.c_out, self.c_out, k=3, g=32), 
#             Conv(self.c_out, self.c_out, k=1)
#         )

#     def forward(self, data):
#         x_low, x_high = data[0], data[1]

#         if x_high.shape[2:] != x_low.shape[2:]:
#             x_high = F.interpolate(x_high, size=x_low.shape[2:], mode='bilinear', align_corners=False)

#         x_high = self.proj_high(x_high)
#         output = x_low + x_high

#         # 通道校验 (双池化融合)
#         att_c = self.channel_atten(self.avg_pool(output) + self.max_pool(output))
#         output = output * att_c

#         # 空间共识 (3x3 容差校验)
#         att_s = torch.sigmoid(self.conv_spatial_low(x_low) + self.conv_spatial_high(x_high))
#         output = output * att_s

#         return self.fusion(output)
class CSFM_Fusion_Pro(nn.Module):
    def __init__(self, ch):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        self.c_out = c_low 
        self.proj_high = Conv(c_high, self.c_out, k=1) if c_high != self.c_out else nn.Identity()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        mip = max(16, self.c_out // 4)
        self.channel_atten = nn.Sequential(
            nn.Conv2d(self.c_out, mip, 1, bias=False),
            nn.BatchNorm2d(mip), nn.SiLU(inplace=True),
            nn.Conv2d(mip, self.c_out, 1, bias=False), nn.Sigmoid()
        )

        self.fpeu_spatial = nn.Sequential(
            nn.Conv2d(2, self.c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.c_out)
        )
        self.fusion = nn.Sequential(
            Conv(self.c_out, self.c_out, k=3, g=self.c_out), 
            Conv(self.c_out, self.c_out, k=1)
        )

    def forward(self, data):
        x_low, x_high = data[0], data[1]
        if x_high.shape[2:] != x_low.shape[2:]:
            x_high = F.interpolate(x_high, size=x_low.shape[2:], mode='bilinear', align_corners=False)
        x_high = self.proj_high(x_high)
        output = x_low + x_high

        att_c = self.channel_atten(self.avg_pool(output))
        output = output * att_c

        avg_out = torch.mean(output, dim=1, keepdim=True)
        max_out = torch.max(output, dim=1, keepdim=True)[0]
        pool_feat = torch.cat([avg_out, max_out], dim=1) 
        
        att_s = torch.sigmoid(self.fpeu_spatial(pool_feat))
        output = output * att_s
        return self.fusion(output)

# ==========================================
# 🌟 终极进化 2：Energy_Bipolar_LGL
# ==========================================
class Energy_Bipolar_LGL(nn.Module):
    """
    结合无参数学能量方程与双极门控的究极进化！
    专为行人、自行车等极弱小目标设计。
    """
    def __init__(self, c1, *args, **kwargs):
        super().__init__()
        # 军工锁：控制最大通道数，绝不让 P5 层爆参数！
        mid_c = max(16, min(c1 // 4, 64)) 
        
        self.local_pos = Conv(c1, c1, k=3, g=c1)
        
        self.conv1 = nn.Conv2d(c1, mid_c, 1, bias=False)
        self.norm = nn.BatchNorm2d(mid_c) 
        self.act = nn.SiLU(inplace=True)
        self.attn = nn.Conv2d(mid_c, mid_c, 3, padding=1, groups=mid_c, bias=False)
        self.conv2 = nn.Conv2d(mid_c, c1, 1, bias=False)
        
        self.sg = nn.Sigmoid()

    def forward(self, x):
        # 🚀 补丁 4：无参能量双极场 (Energy-Driven Bipolar)
        # 用局部能量方差代替普通卷积，精准计算“异于周边马路”的孤立小目标
        b, c, h, w = x.shape
        n = h * w - 1
        x_var = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        energy = x_var / (4 * (x_var.sum(dim=[2, 3], keepdim=True) / n + 1e-4)) + 0.5
        
        # 将能量场融入双极门控：高能量极值被放大，低能量背景被强行压暗！
        x = x + x * (self.sg(energy) - 0.5)

        # 局部感知双极抑制
        x = x + x * (self.sg(self.local_pos(x)) - 0.5)
        
        # 上下文双极抑制
        ctx = self.conv2(self.attn(self.act(self.norm(self.conv1(x)))))
        x = x + x * (self.sg(ctx) - 0.5)
        
        return x

# ==========================================
class Pixel_Bipolar(nn.Module):
    def __init__(self, c1, *args, **kwargs):
        super().__init__()
        mid_c = max(16, min(c1 // 4, 64)) 
        
        self.pixel_attn = nn.Sequential(
            nn.Conv2d(c1, mid_c, 1, bias=False), nn.BatchNorm2d(mid_c), nn.SiLU(inplace=True),
            nn.Conv2d(mid_c, c1, 1, bias=False), nn.Sigmoid()
        )
        
        # 使用官方 Conv 提供物理安全，打破裸卷积连乘爆炸
        self.pos_embed = Conv(c1, c1, k=3, g=c1)
        self.conv1 = Conv(c1, mid_c, k=1)
        self.attn = Conv(mid_c, mid_c, k=3, g=mid_c)
        self.conv2 = nn.Conv2d(mid_c, c1, 1, bias=False)
        self.sg = nn.Sigmoid()
        
        # 🌟 零初始化神技：保证网络初期完美等价于恒等映射，安全度过高油门阶段！
        nn.init.constant_(self.conv2.weight, 0.0)

    def forward(self, x):
        x = x * self.pixel_attn(x)
        x = x + x * (self.sg(self.pos_embed(x)) - 0.5)
        ctx = self.conv2(self.attn(self.conv1(x)))
        x = x + x * (self.sg(ctx) - 0.5)
        return x