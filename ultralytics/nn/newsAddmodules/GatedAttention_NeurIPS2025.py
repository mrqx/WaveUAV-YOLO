import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from ultralytics.nn.modules import C2f, C3, DSConv, Conv
from ultralytics.nn.modules.block import DSC3k, DSBottleneck, FuseModule, C3AH
__all__ = ['GatedAttention','HyperACE_GatedAttention','DSC3k2_GatedAttention']

# MultiHeadAttention 类定义
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        """
        x: (B, T, d_model)
        """
        B, T, _ = x.shape

        q = self.w_q(x)  # (B, T, d_model)
        k = self.w_k(x)
        v = self.w_v(x)

        # 拆成多头
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_probs = F.softmax(attn_scores, dim=-1)  # 每一行和=1

        y = torch.matmul(attn_probs, v)  # (B, n_heads, T, d_head)

        # 合并多头
        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.w_o(y)  # (B, T, d_model)
        return out, attn_probs  # 返回最终输出和注意力权重


# GatedAttention 类定义
class GatedAttention(nn.Module):
    def __init__(self, d_model, n_heads=8,headwise=True, elementwise=True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        # === 门控相关部分 ===
        self.headwise = headwise
        self.elementwise = elementwise

        if headwise and not elementwise:
            gate_out_dim = n_heads
        elif headwise and elementwise:
            gate_out_dim = d_model
        else:
            raise NotImplementedError

        self.gate_proj = nn.Linear(d_model, gate_out_dim)
        # 一般还会有 pre-norm，这里简单用 LayerNorm 表示
        self.ln = nn.LayerNorm(d_model)
    def forward(self, x):
        b, c, h, w = x.shape
        x = rearrange(x, 'b c h w->b (h w) c')
        """
        x: (B, T, d_model)
        """
        B, T, _ = x.shape
        x_norm = self.ln(x)  # pre-norm

        q = self.w_q(x_norm)
        k = self.w_k(x_norm)
        v = self.w_v(x_norm)

        def split_heads(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q = split_heads(q)   # (B, H, T, Dh)
        k = split_heads(k)
        v = split_heads(v)
        mask = None
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_probs = F.softmax(attn_scores, dim=-1)
        y = torch.matmul(attn_probs, v)  # (B, H, T, Dh) = SDPA 输出 Y

        # === Gated Attention 关键部分 ===
        gate_in = x_norm  # (B, T, d_model)

        gate_raw = self.gate_proj(gate_in)  # (B, T, gate_out_dim)
        gate = torch.sigmoid(gate_raw)

        if self.headwise and self.elementwise:
            gate = gate.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        elif self.headwise and not self.elementwise:
            gate = gate.transpose(1, 2).unsqueeze(-1)
        else:
            raise NotImplementedError
        # 乘性门控：Y' = Y ⊙ σ(X W_θ)
        y = y * gate
        # 合并多头并做输出投影
        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.w_o(y)
        return rearrange(out, 'b (h w) c->b c h w', h=h)
#YOLOV13改进
class HyperACE_GatedAttention(nn.Module):
    def __init__(self, c1, c2, n=1, num_hyperedges=8, dsc3k=True, shortcut=False, e1=0.5, e2=1, context="both",
                 channel_adjust=True):
        super().__init__()
        self.c = int(c2 * e1)
        self.cv1 = Conv(c1, 3 * self.c, 1, 1)
        self.cv2 = Conv((4 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            DSC3k(self.c, self.c, 2, shortcut, k1=3, k2=7) if dsc3k else DSBottleneck(self.c, self.c, shortcut=shortcut)
            for _ in range(n)
        )
        self.fuse = FuseModule(c1, channel_adjust)
        self.branch1 = C3AH(self.c, self.c, e2, num_hyperedges, context)
        self.branch2 = C3AH(self.c, self.c, e2, num_hyperedges, context)
        self.att = GatedAttention(c2)

    def forward(self, X):
        x = self.fuse(X)
        y = list(self.cv1(x).chunk(3, 1))
        out1 = self.branch1(y[1])
        out2 = self.branch2(y[1])
        y.extend(m(y[-1]) for m in self.m)
        y[1] = out1
        y.append(out2)
        return self.att(self.cv2(torch.cat(y, 1)))

class DSBottleneck_GatedAttention(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.add = shortcut and c1 == c2
        self.att = GatedAttention(c2)
    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return self.att(x + y) if self.add else self.att(y)

class DSC3k_GatedAttention(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_GatedAttention(
                    c_, c_,
                    shortcut=shortcut,
                    e=1.0,
                    k1=k1,
                    k2=k2,
                    d2=d2
                )
                for _ in range(n)
            )
        )

class DSC3k2_GatedAttention(C2f):
    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_GatedAttention(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_GatedAttention(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))

