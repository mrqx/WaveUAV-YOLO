import math
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

import math
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['C2f_AMSB', 'WHFD', 'ASSF', 'DSSF','SimAM']

from ultralytics.nn.modules import C2f, Conv

# ================= 0. 补充缺失的小波滤波器生成函数 =================
def create_wavelet_filter(wave, in_size, dtype=torch.float32):
    """
    根据给定的 pywt 小波类型（如 'db1'），生成用于 2D 离散小波变换的滤波器权重，
    并将其形状适配为 PyTorch 的分组卷积格式。
    """
    w = pywt.Wavelet(wave)
    # 提取 1D 高通和低通滤波器并做反转 (匹配 PyTorch F.conv2d 互相关的计算方向)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=dtype)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=dtype)
    
    # 通过外积组合出 2D 滤波器的四个分量：LL(低频), LH(水平高频), HL(垂直高频), HH(对角线高频)
    dec_filters = torch.stack([
        dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)
    ], dim=0)
    
    # 扩展通道维度以匹配 F.conv2d 中的 groups=in_channels 参数
    # 最终形状：(4 * in_size, 1, K, K) 
    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)
    
    return dec_filters


# ================= 1. 基础组件与注意力 =================
def _init_weights(module):
    if isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
        fan_out //= module.groups
        nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)

def act_layer(inplace=True):
    return nn.SiLU(inplace)

class CoordAtt(nn.Module):
    """🌟 满血版坐标注意力：用于融合后的精细坐标梳理，拉升 mAP 上限"""
    def __init__(self, inp, reduction=16): 
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU(inplace=True) 
        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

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
        return identity * self.conv_w(x_w).sigmoid() * self.conv_h(x_h).sigmoid()

# ================= 2. 主干：AMSB (非对称多尺度主干块) =================
class AMSB_Block(nn.Module):
    """🌟 算力解放版：恢复 3x3 核心分支的跨通道交流能力，极大增强特征厚度"""
    def __init__(self, in_c, out_c, shortcut=True, e=0.5):
        super().__init__()
        ex_c = int(in_c * e)
        self.use_shortcut = shortcut and in_c == out_c
        
        self.cv1 = nn.Sequential(nn.Conv2d(in_c, ex_c, 1, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        
        # 🌟 核心解封：去掉了 groups=ex_c，改为 groups=4（既有强大的跨通道融合，又不至于参数爆炸）
        self.m3 = nn.Sequential(nn.Conv2d(ex_c, ex_c, 3, 1, 1, groups=4, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        
        # 1x3 和 3x1 保持深度可分离，专门捕获长条形目标的边缘，极其省参数
        self.dw_h = nn.Sequential(nn.Conv2d(ex_c, ex_c, (1, 3), 1, (0, 1), groups=ex_c, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        self.dw_w = nn.Sequential(nn.Conv2d(ex_c, ex_c, (3, 1), 1, (1, 0), groups=ex_c, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        
        self.cv2 = nn.Sequential(
            nn.Conv2d(ex_c * 3, out_c, 1, bias=False), 
            nn.BatchNorm2d(out_c)
        )
        self.apply(_init_weights)

    def forward(self, x):
        x1 = self.cv1(x)
        out = self.cv2(torch.cat([self.m3(x1), self.dw_h(x1), self.dw_w(x1)], dim=1))
        return x + out if self.use_shortcut else out

class C2f_AMSB(C2f): 
    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5, g=1, **kwargs):
        super().__init__(c1, c2, n, shortcut, g, e)
        # 内部 e=1.0，强制不压缩内部通道维度
        self.m = nn.ModuleList(AMSB_Block(self.c, self.c, shortcut=shortcut, e=1.0) for _ in range(n))

# ================= 3. 下采样：WHFD (小波高频下采样) =================
class WHFD(nn.Module):  
    """🌟 容量恢复版：采用原生重型空间卷积打底，辅以高频掩码，坚决不丢小目标"""
    def __init__(self, in_channels, out_ch, wt_type='db4'):
        super().__init__()
        # 👇 就是这里调用了补充的辅助函数
        self.register_buffer('wt_filter', create_wavelet_filter(wt_type, in_channels, torch.float32))
        
        # 🌟 核心解封：废除 group=in_channels，恢复了满血厚重的 3x3 跨步卷积
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), act_layer()
        )
        
        self.hf_proj = nn.Sequential(
            nn.Conv2d(in_channels * 3, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), act_layer()
        )
        
        self.hf_gate = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, groups=out_ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        if x.shape[2] % 2 != 0 or x.shape[3] % 2 != 0:
            x = F.pad(x, (0, x.shape[3] % 2, 0, x.shape[2] % 2))

        # 强大的原生卷积负责底座
        x_sp = self.spatial_conv(x)
        
        b, c, h, w = x.shape
        pad = max(0, (self.wt_filter.shape[2] // 2 - 1))
        x_wt = F.conv2d(x, self.wt_filter.to(x.device, x.dtype), stride=2, groups=c, padding=pad)
        x_wt = x_wt.reshape(b, c, 4, h // 2, w // 2)
        
        # 切掉模糊的低频，提纯小目标高频边缘
        x_high = x_wt[:, :, 1:, :, :].reshape(b, c * 3, h // 2, w // 2)
        x_hf = self.hf_proj(x_high)
        
        # 叠加提亮与残差边界补充
        return act_layer()(x_sp + x_sp * self.hf_gate(x_hf) + x_hf)

# ================= 4. 特征融合：ASSF (解耦空间-语义融合) =================
class ASSF(nn.Module):
    """
    🚀 改进版解耦空间-语义融合 (ASSF-v2)
    专为无人机极小目标设计：
    1. 通道门控：引入 MaxPool 保护高频极值响应，防止小目标被背景淹没。
    2. 空间门控：采用 CBAM 风格的大核(7x7)特征提取，精准框定小目标位置。
    3. 特征融合：移除冗余的 CoordAtt，采用轻量化深度可分离卷积，防过拟合并控制参数量。
    """
    def __init__(self, ch):
        super().__init__()
        # YAML 传进来的是 [c_low(底层大图通道), c_high(高层小图通道)]
        if isinstance(ch, list):
            c_low, c_high = ch[0], ch[1]
            out_ch = ch[0] 
        else:
            c_high = c_low = out_ch = ch
            
        self.proj_low = Conv(c_low, out_ch, k=1) if c_low != out_ch else nn.Identity()
        self.proj_high = Conv(c_high, out_ch, k=1) if c_high != out_ch else nn.Identity()
        
        # 1. 改进的空间门控 (Spatial Gate)：由底层大图生成空间位置掩码，指导高层小图
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False), 
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        # 2. 改进的通道门控 (Channel Gate)：由高层小图生成类别通道掩码，指导底层大图
        mip = max(16, out_ch // 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(out_ch, mip, 1, bias=False),
            nn.BatchNorm2d(mip),
            nn.SiLU(inplace=True),
            nn.Conv2d(mip, out_ch, 1, bias=False)
        )
        
        # 3. 改进的融合层：使用轻量化深度可分离卷积替代沉重的 CoordAtt
        self.fusion = nn.Sequential(
            Conv(out_ch * 2, out_ch * 2, k=3, g=out_ch * 2), # 深度卷积捕获局部空间
            Conv(out_ch * 2, out_ch, k=1)                    # 逐点卷积降维与通道融合
        )

    def forward(self, data):
        # data[0] 是底层大分辨率图(富含细节)，data[1] 是高层小分辨率图(富含语义)
        x_large, x_small = data[0], data[1]
        
        # 将高层小图上采样，对齐底层大图的分辨率
        if x_small.shape[2:] != x_large.shape[2:]:
            x_small = F.interpolate(x_small, size=x_large.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_large)
        x_h = self.proj_high(x_small)

        # ====== 解耦双向引导 ======
        
        # (1) 空间引导：提取底层大图的精准位置轮廓，去噪高层语义的上采样“马赛克”噪声
        x_l_max = torch.max(x_l, dim=1, keepdim=True)[0]
        x_l_avg = torch.mean(x_l, dim=1, keepdim=True)
        s_mask = self.spatial_gate(torch.cat([x_l_max, x_l_avg], dim=1))
        x_h_refined = x_h + x_h * s_mask  

        # (2) 通道引导：提取高层语义的通道权重，过滤底层大图的无效背景
        # 🚀 致命修复：必须结合 MaxPool 保护极小目标的高频响应！
        h_max = F.adaptive_max_pool2d(x_h, 1)
        h_avg = F.adaptive_avg_pool2d(x_h, 1)
        c_mask = torch.sigmoid(self.channel_mlp(h_max) + self.channel_mlp(h_avg))
        x_l_refined = x_l + x_l * c_mask

        # 特征拼接 -> 轻量级融合
        x_fused = torch.cat([x_l_refined, x_h_refined], dim=1)
        return self.fusion(x_fused)
        # ================= 5 =================
class DSSF(nn.Module):
    """Drop-in replacement for Concat in YOLO Neck"""
    def __init__(self, ch):
        super().__init__()
        c1, c2 = ch[0], ch[1] # c1是深层通道，c2是浅层通道
        
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(c2, c2 // 2, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2 // 2, c2, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        x1, x2 = x[0], x[1]
        if x1.shape[2:] != x2.shape[2:]:
            x2 = F.interpolate(x2, size=x1.shape[2:], mode='nearest')
            
        # x1 guides x2 spatially
        s_feat = torch.cat([torch.max(x1, 1, keepdim=True)[0], torch.mean(x1, 1, keepdim=True)], 1)
        x2_refined = x2 * self.spatial_gate(s_feat)
        
        # x2 guides x1 channel-wise
        x1_refined = x1 * self.channel_gate(x2)
        
        return torch.cat([x1_refined, x2_refined], dim=1)

from ultralytics.nn.modules import C2f, Conv

# ================= 0. 补充缺失的小波滤波器生成函数 =================
def create_wavelet_filter(wave, in_size, dtype=torch.float32):
    """
    根据给定的 pywt 小波类型（如 'db1'），生成用于 2D 离散小波变换的滤波器权重，
    并将其形状适配为 PyTorch 的分组卷积格式。
    """
    w = pywt.Wavelet(wave)
    # 提取 1D 高通和低通滤波器并做反转 (匹配 PyTorch F.conv2d 互相关的计算方向)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=dtype)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=dtype)
    
    # 通过外积组合出 2D 滤波器的四个分量：LL(低频), LH(水平高频), HL(垂直高频), HH(对角线高频)
    dec_filters = torch.stack([
        dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)
    ], dim=0)
    
    # 扩展通道维度以匹配 F.conv2d 中的 groups=in_channels 参数
    # 最终形状：(4 * in_size, 1, K, K) 
    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)
    
    return dec_filters


# ================= 1. 基础组件与注意力 =================
def _init_weights(module):
    if isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
        fan_out //= module.groups
        nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)

def act_layer(inplace=True):
    return nn.SiLU(inplace)

class CoordAtt(nn.Module):
    """🌟 满血版坐标注意力：用于融合后的精细坐标梳理，拉升 mAP 上限"""
    def __init__(self, inp, reduction=16): 
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU(inplace=True) 
        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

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
        return identity * self.conv_w(x_w).sigmoid() * self.conv_h(x_h).sigmoid()

# ================= 2. 主干：AMSB (非对称多尺度主干块) =================
class AMSB_Block(nn.Module):
    """🌟 算力解放版：恢复 3x3 核心分支的跨通道交流能力，极大增强特征厚度"""
    def __init__(self, in_c, out_c, shortcut=True, e=0.5):
        super().__init__()
        ex_c = int(in_c * e)
        self.use_shortcut = shortcut and in_c == out_c
        
        self.cv1 = nn.Sequential(nn.Conv2d(in_c, ex_c, 1, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        
        # 🌟 核心解封：去掉了 groups=ex_c，改为 groups=4（既有强大的跨通道融合，又不至于参数爆炸）
        self.m3 = nn.Sequential(nn.Conv2d(ex_c, ex_c, 3, 1, 1, groups=4, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        
        # 1x3 和 3x1 保持深度可分离，专门捕获长条形目标的边缘，极其省参数
        self.dw_h = nn.Sequential(nn.Conv2d(ex_c, ex_c, (1, 3), 1, (0, 1), groups=ex_c, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        self.dw_w = nn.Sequential(nn.Conv2d(ex_c, ex_c, (3, 1), 1, (1, 0), groups=ex_c, bias=False), nn.BatchNorm2d(ex_c), act_layer())
        
        self.cv2 = nn.Sequential(
            nn.Conv2d(ex_c * 3, out_c, 1, bias=False), 
            nn.BatchNorm2d(out_c)
        )
        self.apply(_init_weights)

    def forward(self, x):
        x1 = self.cv1(x)
        out = self.cv2(torch.cat([self.m3(x1), self.dw_h(x1), self.dw_w(x1)], dim=1))
        return x + out if self.use_shortcut else out

class C2f_AMSB(C2f): 
    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5, g=1, **kwargs):
        super().__init__(c1, c2, n, shortcut, g, e)
        # 内部 e=1.0，强制不压缩内部通道维度
        self.m = nn.ModuleList(AMSB_Block(self.c, self.c, shortcut=shortcut, e=1.0) for _ in range(n))

# ================= 3. 下采样：WHFD (小波高频下采样) =================
class WHFD(nn.Module):  
    """🌟 容量恢复版：采用原生重型空间卷积打底，辅以高频掩码，坚决不丢小目标"""
    def __init__(self, in_channels, out_ch, wt_type='db4'):
        super().__init__()
        # 👇 就是这里调用了补充的辅助函数
        self.register_buffer('wt_filter', create_wavelet_filter(wt_type, in_channels, torch.float32))
        
        # 🌟 核心解封：废除 group=in_channels，恢复了满血厚重的 3x3 跨步卷积
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), act_layer()
        )
        
        self.hf_proj = nn.Sequential(
            nn.Conv2d(in_channels * 3, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), act_layer()
        )
        
        self.hf_gate = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, groups=out_ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        if x.shape[2] % 2 != 0 or x.shape[3] % 2 != 0:
            x = F.pad(x, (0, x.shape[3] % 2, 0, x.shape[2] % 2))

        # 强大的原生卷积负责底座
        x_sp = self.spatial_conv(x)
        
        b, c, h, w = x.shape
        pad = max(0, (self.wt_filter.shape[2] // 2 - 1))
        x_wt = F.conv2d(x, self.wt_filter.to(x.device, x.dtype), stride=2, groups=c, padding=pad)
        x_wt = x_wt.reshape(b, c, 4, h // 2, w // 2)
        
        # 切掉模糊的低频，提纯小目标高频边缘
        x_high = x_wt[:, :, 1:, :, :].reshape(b, c * 3, h // 2, w // 2)
        x_hf = self.hf_proj(x_high)
        
        # 叠加提亮与残差边界补充
        return act_layer()(x_sp + x_sp * self.hf_gate(x_hf) + x_hf)

# ================= 4. 特征融合：ASSF (解耦空间-语义融合) =================
class ASSF(nn.Module):
    """
    🚀 改进版解耦空间-语义融合 (ASSF-v2)
    专为无人机极小目标设计：
    1. 通道门控：引入 MaxPool 保护高频极值响应，防止小目标被背景淹没。
    2. 空间门控：采用 CBAM 风格的大核(7x7)特征提取，精准框定小目标位置。
    3. 特征融合：移除冗余的 CoordAtt，采用轻量化深度可分离卷积，防过拟合并控制参数量。
    """
    def __init__(self, ch):
        super().__init__()
        # YAML 传进来的是 [c_low(底层大图通道), c_high(高层小图通道)]
        if isinstance(ch, list):
            c_low, c_high = ch[0], ch[1]
            out_ch = ch[0] 
        else:
            c_high = c_low = out_ch = ch
            
        self.proj_low = Conv(c_low, out_ch, k=1) if c_low != out_ch else nn.Identity()
        self.proj_high = Conv(c_high, out_ch, k=1) if c_high != out_ch else nn.Identity()
        
        # 1. 改进的空间门控 (Spatial Gate)：由底层大图生成空间位置掩码，指导高层小图
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False), 
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        # 2. 改进的通道门控 (Channel Gate)：由高层小图生成类别通道掩码，指导底层大图
        mip = max(16, out_ch // 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(out_ch, mip, 1, bias=False),
            nn.BatchNorm2d(mip),
            nn.SiLU(inplace=True),
            nn.Conv2d(mip, out_ch, 1, bias=False)
        )
        
        # 3. 改进的融合层：使用轻量化深度可分离卷积替代沉重的 CoordAtt
        self.fusion = nn.Sequential(
            Conv(out_ch * 2, out_ch * 2, k=3, g=out_ch * 2), # 深度卷积捕获局部空间
            Conv(out_ch * 2, out_ch, k=1)                    # 逐点卷积降维与通道融合
        )

    def forward(self, data):
        # data[0] 是底层大分辨率图(富含细节)，data[1] 是高层小分辨率图(富含语义)
        x_large, x_small = data[0], data[1]
        
        # 将高层小图上采样，对齐底层大图的分辨率
        if x_small.shape[2:] != x_large.shape[2:]:
            x_small = F.interpolate(x_small, size=x_large.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_large)
        x_h = self.proj_high(x_small)

        # ====== 解耦双向引导 ======
        
        # (1) 空间引导：提取底层大图的精准位置轮廓，去噪高层语义的上采样“马赛克”噪声
        x_l_max = torch.max(x_l, dim=1, keepdim=True)[0]
        x_l_avg = torch.mean(x_l, dim=1, keepdim=True)
        s_mask = self.spatial_gate(torch.cat([x_l_max, x_l_avg], dim=1))
        x_h_refined = x_h + x_h * s_mask  

        # (2) 通道引导：提取高层语义的通道权重，过滤底层大图的无效背景
        # 🚀 致命修复：必须结合 MaxPool 保护极小目标的高频响应！
        h_max = F.adaptive_max_pool2d(x_h, 1)
        h_avg = F.adaptive_avg_pool2d(x_h, 1)
        c_mask = torch.sigmoid(self.channel_mlp(h_max) + self.channel_mlp(h_avg))
        x_l_refined = x_l + x_l * c_mask

        # 特征拼接 -> 轻量级融合
        x_fused = torch.cat([x_l_refined, x_h_refined], dim=1)
        return self.fusion(x_fused)
        # ================= 5 =================
class DSSF(nn.Module):
    """Drop-in replacement for Concat in YOLO Neck"""
    def __init__(self, ch):
        super().__init__()
        c1, c2 = ch[0], ch[1]  # c1是深层通道，c2是浅层通道
        
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        # 修改：输出通道数改为 c1（深层通道数）
        self.channel_gate = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(c2, c1 // 2, 1, bias=False),   # 输入c2，中间c1//2
            nn.SiLU(inplace=True),
            nn.Conv2d(c1 // 2, c1, 1, bias=False),   # 输出c1
            nn.Sigmoid()
        )

    def forward(self, x):
        x1, x2 = x[0], x[1]
        if x1.shape[2:] != x2.shape[2:]:
            x2 = F.interpolate(x2, size=x1.shape[2:], mode='nearest')
            
        # x1 guides x2 spatially
        s_feat = torch.cat([torch.max(x1, 1, keepdim=True)[0], torch.mean(x1, 1, keepdim=True)], 1)
        x2_refined = x2 * self.spatial_gate(s_feat)
        
        # x2 guides x1 channel-wise (现在channel_gate输出c1，与x1匹配)
        x1_refined = x1 * self.channel_gate(x2)
        
        return torch.cat([x1_refined, x2_refined], dim=1)

class SimAM(nn.Module):
    """
    SimAM: 0 参数量的 3D 注意力机制
    专治小目标送入检测头前的特征提纯
    """
    # 🌟 终极防报错：吸收掉 YOLO 解析器可能传来的 c1 以及任何多余参数，完全不需要去管 task.py！
    def __init__(self, c1=None, e_lambda=1e-4, *args, **kwargs):
        super().__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.activaton(y)