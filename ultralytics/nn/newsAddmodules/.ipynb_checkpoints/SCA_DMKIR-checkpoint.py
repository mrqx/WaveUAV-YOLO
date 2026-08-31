import math
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['DSC3k2_SCA_DMKIR', 'HFA_WDS', 'HFFE']

from ultralytics.nn.modules import C3, C2f, Conv

# ================= 1. 基础工具与注意力组件 =================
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

def act_layer(act, inplace=True):
    return nn.SiLU(inplace) 
    
class CoordAtt(nn.Module):
    """🌟 满血版坐标注意力：压缩率调回 16，保留丰富的 X/Y 坐标细节"""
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

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))

# ================= 2. 主干：SCA_DMKIR (🌟 解除封印：恢复特征拼接 Concat) =================
class DenseMultiScaleDWConv(nn.Module):
    """恢复全通道拼接！允许参数合理增加，换取无损的多尺度特征组合！"""
    def __init__(self, in_channels, activation='silu'):
        super().__init__()
        self.dw3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels), act_layer(activation, inplace=True)
        )
        self.dw5 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 5, 1, 2, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels), act_layer(activation, inplace=True)
        )

    def forward(self, x):
        # 🌟 恢复 Concat！保留 100% 的感受野特征，彻底消灭混叠！
        return torch.cat([self.dw3(x), self.dw5(x)], dim=1)

class SCA_DMKIR(nn.Module):
    def __init__(self, in_c, out_c, stride=1, expansion_factor=2, activation='silu', shortcut=True): 
        super().__init__()
        self.stride = stride
        self.in_c = in_c
        self.out_c = out_c
        self.use_skip_connection = True if (self.stride == 1 and shortcut) else False

        self.ex_c = int(self.in_c * expansion_factor)
        self.pconv1 = nn.Sequential(
            nn.Conv2d(self.in_c, self.ex_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.ex_c), act_layer(activation, inplace=True)
        )
        
        self.ms_dw = DenseMultiScaleDWConv(self.ex_c, activation=activation)
        
        # 拼接后通道数翻倍，交给 CoordAtt 梳理
        self.combined_channels = self.ex_c * 2
        self.coord_att = CoordAtt(self.combined_channels, reduction=16)

        self.pconv2 = nn.Sequential(
            nn.Conv2d(self.combined_channels, self.out_c, 1, 1, 0, bias=False), nn.BatchNorm2d(self.out_c),
        )
        if self.use_skip_connection and (self.in_c != self.out_c):
            self.conv1x1 = nn.Conv2d(self.in_c, self.out_c, 1, 1, 0, bias=False)
        self.apply(_init_weights)

    def forward(self, x):
        pout1 = self.pconv1(x)
        dout = self.ms_dw(pout1) 
        dout = self.coord_att(dout)
        out = self.pconv2(dout)
        if self.use_skip_connection:
            if self.in_c != self.out_c: 
                x = self.conv1x1(x)
            return x + out
        return out

class DSC3k_SCA_DMKIR(C3): 
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k1=3, k2=5, d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(SCA_DMKIR(c_, c_, shortcut=shortcut) for _ in range(n)))

class DSC3k2_SCA_DMKIR(C2f): 
    def __init__(self, c1, c2, n=1, dsc3k=False, e=0.5, g=1, shortcut=True, k1=3, k2=7, d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k: 
            self.m = nn.ModuleList(DSC3k_SCA_DMKIR(self.c, self.c, n=2, shortcut=shortcut, g=g, e=1.0) for _ in range(n))
        else: 
            self.m = nn.ModuleList(SCA_DMKIR(self.c, self.c, shortcut=shortcut) for _ in range(n))

# ================= 3. 下采样：HFA_WDS (🌟 恢复高容量融合) =================
def create_wavelet_filter(wave, in_size, type=torch.float32):
    w = pywt.Wavelet(wave)
    dec_hi, dec_lo = torch.tensor(w.dec_hi[::-1], dtype=type), torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0)*dec_lo.unsqueeze(1), dec_lo.unsqueeze(0)*dec_hi.unsqueeze(1), dec_hi.unsqueeze(0)*dec_lo.unsqueeze(1), dec_hi.unsqueeze(0)*dec_hi.unsqueeze(1)], dim=0)
    return dec_filters[:, None].repeat(in_size, 1, 1, 1)

class HFA_WDS(nn.Module):  
    def __init__(self, in_channels, out_ch, wt_type='db1'):
        super().__init__()
        self.register_buffer('wt_filter', create_wavelet_filter(wt_type, in_channels, torch.float32))
        
        # 不再提前砍通道！让空间分支和小波分支都保持满血 out_ch！
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels), nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True)
        )  
        self.wt_proj = nn.Sequential(
            nn.Conv2d(in_channels * 4, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True)
        )
        self.cross_sa = SpatialAttention(kernel_size=7)
        self.wavelet_scale = nn.Parameter(torch.ones(1, out_ch, 1, 1) * 0.1)
        self.fusion = Conv(out_ch * 2, out_ch, k=1, s=1)

    def forward(self, x):
        if x.shape[2] % 2 != 0 or x.shape[3] % 2 != 0:
            x = F.pad(x, (0, x.shape[3] % 2, 0, x.shape[2] % 2))

        x_sp = self.spatial_conv(x)
        b, c, h, w = x.shape
        pad = max(0, (self.wt_filter.shape[2] // 2 - 1))
        x_wt = F.conv2d(x, self.wt_filter.to(x.device, x.dtype), stride=2, groups=c, padding=pad)
        x_wt = x_wt.reshape(b, c * 4, h // 2, w // 2)
        
        x_wt = self.wt_proj(x_wt) * self.wavelet_scale
        x_wt = x_wt * self.cross_sa(x_sp)

        # 全容量拼接后通过融合层降维
        return self.fusion(torch.cat([x_sp, x_wt], dim=1))

# ================= 4. 特征融合：HFFE_Pro (🌟 满血学习型交叉掩码版) =================
class LearnableCBRMask(nn.Module):
    """带参数的真实卷积掩码：恢复你原版 HFFE 最强悍的特征学习能力"""
    def __init__(self, channels):
        super().__init__()
        mid_c = max(16, channels // 8)
        self.net = nn.Sequential(
            nn.Conv2d(channels, mid_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_c), nn.SiLU(inplace=True),
            nn.Conv2d(mid_c, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

class HFFE(nn.Module):
    def __init__(self, feature_low_channel, feature_high_channel, kernel_size=3):
        super().__init__()
        out_channels = feature_high_channel 
        
        self.proj_low = Conv(feature_low_channel, out_channels, k=1) if feature_low_channel != out_channels else nn.Identity()
        self.proj_high = Conv(feature_high_channel, out_channels, k=1) if feature_high_channel != out_channels else nn.Identity()
        
        # 🌟 引入带参数的强力掩码生成器，完美平替你原版厚重的 6 层全映射！
        self.mask_low = LearnableCBRMask(out_channels)
        self.mask_high = LearnableCBRMask(out_channels)
        
        self.ca = CoordAtt(out_channels * 2, reduction=16)
        self.fusion = Conv(out_channels * 2, out_channels, k=1, s=1)

    def forward(self, data):
        x_low, x_high = data 
        if x_high.shape[2:] != x_low.shape[2:]:
            x_high = F.interpolate(x_high, size=x_low.shape[2:], mode='bilinear', align_corners=False)

        x_l = self.proj_low(x_low)
        x_h = self.proj_high(x_high)

        # 强力学习型门控，保留原生特征的同时完美过滤交叉噪声
        x_low_guided = x_l + x_l * self.mask_high(x_h)
        x_high_guided = x_h + x_h * self.mask_low(x_l)

        # 正交拼接
        x_fused = torch.cat([x_low_guided, x_high_guided], dim=1)
        x_fused = self.ca(x_fused)
        
        return self.fusion(x_fused)