import torch
from torch import nn, Tensor
from torch.nn import functional as F
__all__= ['Hint']

from ultralytics.nn.modules import Conv


#https://arxiv.org/abs/2406.13445
def scaled_dot_product_attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    temp = query.bmm(key.transpose(1, 2))
    scale = query.size(-1) ** 0.5
    softmax = F.softmax(temp / scale, dim=-1)
    return softmax.bmm(value)
    # temp = torch.einsum("bqd,bkd->bqk", query, key)
    # scale = query.size(-1) ** 0.5
    # attention_weights = F.softmax(temp / scale, dim=-1)
    # return torch.einsum("bqk,bkv->bqv", attention_weights, value)


class HeadAttention(nn.Module):
    def __init__(self, dim_in: int, dim_k: int, dim_v: int):
        super().__init__()
        self.q = nn.Linear(dim_in, dim_k)
        self.k = nn.Linear(dim_in, dim_k)
        self.v = nn.Linear(dim_in, dim_v)

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        return scaled_dot_product_attention(self.q(query), self.k(key), self.v(value))


class CrossAttention(nn.Module):
    def __init__(self, qv_in_channels, k_in_channels):
        super(CrossAttention, self).__init__()
        self.conv_query = nn.Conv2d(in_channels=qv_in_channels, out_channels=qv_in_channels, kernel_size=1, bias=True)
        self.conv_key = nn.Conv2d(in_channels=k_in_channels, out_channels=k_in_channels, kernel_size=1, bias=True)
        self.conv_value = nn.Conv2d(in_channels=qv_in_channels, out_channels=k_in_channels, kernel_size=1, bias=True)
        self.conv_out = nn.Sequential(
            nn.BatchNorm2d(qv_in_channels, eps=0.0001, momentum=0.95),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels=qv_in_channels, out_channels=qv_in_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels=qv_in_channels, out_channels=qv_in_channels, kernel_size=1, bias=True),
        )
    def forward(self, q, v):
        query = self.conv_query(q)
        key = self.conv_key(v)
        value = self.conv_value(q)

        query = query.view(query.size(0), query.size(1), -1)
        key = key.view(key.size(0), key.size(1), -1)
        value = value.view(value.size(0), value.size(1), -1)

        out = scaled_dot_product_attention(query, key, value)

        out = out.permute(0, 2, 1).contiguous()
        out = out.view(q.size(0), -1, q.size(2), q.size(3))
        out = self.conv_out(out)

        return out
class CNA1x1(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(CNA1x1, self).__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 1)
        self.norm1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.ReLU(inplace=True)

    def forward(self, input):
        x = self.conv1(input)
        x = self.norm1(x)
        x = self.act1(x)
        return x


class CNA3x3(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(CNA3x3, self).__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.ReLU(inplace=True)

    def forward(self, input):
        x = self.conv1(input)
        x = self.norm1(x)
        x = self.act1(x)
        return x


class DoubleCNA3x3(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super(DoubleCNA3x3, self).__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.CNA1 = CNA3x3(in_ch, mid_ch)
        self.CNA2 = CNA3x3(mid_ch, out_ch)
        self.outproj = nn.Conv2d(out_ch, out_ch, 1)

    def forward(self, input):
        x = self.CNA1(input)
        x = self.CNA2(x)
        x = self.outproj(x)
        return x


class ResidualDoubleCNA3x3(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super(ResidualDoubleCNA3x3, self).__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.double_cna = DoubleCNA3x3(in_ch, out_ch, mid_ch)
        self.align = CNA1x1(in_ch, out_ch) if in_ch != out_ch else nn.Identity()
        self.outproj = nn.Conv2d(out_ch, out_ch, 1)

    def forward(self, input):
        x = self.double_cna(input)
        x = x + self.align(input)
        x = self.outproj(x)
        return x


class MLP(nn.Module):
    """
    Implementation of MLP with 1*1 convolutions.
    Input: tensor with shape [B, C, H, W]
    """

    def __init__(self, in_ch, mid_ch=None, out_ch=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_ch = out_ch or in_ch
        mid_ch = mid_ch or in_ch
        self.fc1 = nn.Conv2d(in_ch, mid_ch, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(mid_ch, out_ch, 1)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Hint(torch.nn.Module):
    def __init__(self, in_ch, outc,out_ch=32):
        super().__init__()
        mid_ch = 4*out_ch

        avgpool_k = 3
        self.avgpool_padding = (avgpool_k - 1) // 2
        self.avgpool = torch.nn.AvgPool2d(avgpool_k, 1, padding=self.avgpool_padding)

        maxpool_k = 3
        self.maxpool_padding = (maxpool_k - 1) // 2
        self.maxpool = torch.nn.MaxPool2d(maxpool_k, 1, padding=self.maxpool_padding)

        self.x_proj = CNA3x3(in_ch, mid_ch)
        self.hint_proj = DoubleCNA3x3(in_ch * 2, mid_ch)
        self.cross_attn = CrossAttention(mid_ch, mid_ch)
        self.mlp_fnorm = torch.nn.BatchNorm2d(mid_ch)
        self.mlp = MLP(mid_ch, mid_ch * 2, out_ch)
        self.Conv = Conv(out_ch,outc,3,2,1)
    def forward(self, x):
        avgpooling = self.avgpool(x.detach())
        maxpooling = self.maxpool(x.detach())
        hint = self.hint_proj(torch.cat([x - avgpooling, x - maxpooling], dim=1))
        x_d = self.x_proj(x)
        attn = self.cross_attn(x_d, hint)
        x_d = self.mlp_fnorm(x_d + attn)
        mlp_res = self.mlp(x_d)
        out = self.Conv(mlp_res)
        return out

