import torch
import torch.nn as nn
from torch.nn import functional as F
from ultralytics.nn.modules import C3, Conv, C2f
from ultralytics.nn.modules.block import C3AH, DSBottleneck, DSC3k, FuseModule

__all__=['SPAttention','DSC3k2_SPAttention','HyperACE_SPAttention']
class SpectralFilter(nn.Module):
    """Spectral pooling filter"""

    def __init__(self, H, W, r, lamb):
        super().__init__()
        filter_tensor = self._CircleFilter(H, W, r, lamb).unsqueeze(0)  # (1, H, W)
        self.register_buffer('filter', filter_tensor)  # ← 修复 deepcopy 问题

    def _CircleFilter(self, H, W, r, lamb):
        """
        Create a circular low-pass/high-pass filter
        """
        x_center = W // 2
        y_center = H // 2
        X, Y = torch.meshgrid(torch.arange(0, H, 1), torch.arange(0, W, 1), indexing="ij")
        circle = torch.sqrt((X - x_center) ** 2 + (Y - y_center) ** 2)

        lp_F = (circle < r).float()
        hp_F = (circle > r).float()

        combined_Filter = lp_F * lamb + hp_F * (1 - lamb)
        combined_Filter[~(circle < r) & ~(circle > r)] = (lamb + (1 - lamb)) / 3  # cutoff

        return combined_Filter

    def _shift(self, x):
        """FFT shift to center low frequencies"""
        return torch.fft.fftshift(x)

    def _ishift(self, x):
        """Inverse FFT shift"""
        return torch.fft.ifftshift(x)

    def forward(self, x):
        _, _, in_H, in_W = x.shape
        dtype = x.dtype
        device = x.device
        filt = self.filter.to(dtype).to(device)

        # FFT
        x = self._shift(torch.fft.fft2(x, dim=(2, 3), norm='ortho'))

        # Resize filter if needed
        _, f_H, f_W = filt.shape
        if (in_H, in_W) != (f_H, f_W):
            pad_h = in_H - f_H
            pad_w = in_W - f_W
            padding = (
                pad_w // 2 + pad_w % 2, pad_w // 2,
                pad_h // 2 + pad_h % 2, pad_h // 2
            )
            filt = F.pad(filt, padding, mode='constant', value=filt[0, 0, 0])

        x = filt * x

        # iFFT
        x = torch.fft.ifft2(self._ishift(x), s=(in_H, in_W), dim=(2, 3), norm='ortho').real.to(dtype)
        return x


class SPAttention(nn.Module):
    """
    Spectral Pooling Attention Module for SPANet
    """

    def __init__(self, dim=64, HW=224, k_size=7, r=2 ** 5):
        super().__init__()
        self.lambs = [lamb for lamb in torch.arange(0.7, 0.9, 0.1)]  # e.g. [0.7, 0.8]
        self.n_chunk = len(self.lambs)

        H = W = HW
        dims = [chunk.shape[0] for chunk in torch.chunk(torch.ones(dim), self.n_chunk, dim=0)]

        self.proj_in = nn.Conv2d(dim, dim, 1)  # pointwise conv
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, (1, k_size), padding=(0, k_size // 2), groups=dim),
            nn.Conv2d(dim, dim, (k_size, 1), padding=(k_size // 2, 0), groups=dim),
        )
        self.proj_out = nn.Conv2d(dim, dim, 1)

        self.sps = nn.ModuleList(
            [SpectralFilter(H, W, r, lamb) for lamb in self.lambs]
        )
        self.pws = nn.ModuleList(
            [nn.Conv2d(dims[i], dim, 1) for i in range(self.n_chunk)]
        )

    def forward(self, x):
        # Token interaction
        x = self.proj_in(x)
        x = self.conv(x)

        # Spectral pooling & modulation
        chunks = list(torch.chunk(x.clone(), self.n_chunk, dim=1))
        feat_bank = [self.sps[i](chunks[i]) for i in range(self.n_chunk)]
        ctx = sum([self.pws[i](feat_bank[i]) for i in range(self.n_chunk)])  # context aggregation
        x = x * ctx  # modulation

        # Aggregation
        x = self.proj_out(x)
        return x

#YOLOV13改进
class HyperACE_SPAttention(nn.Module):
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
        self.att = SPAttention(c2)

    def forward(self, X):
        x = self.fuse(X)
        y = list(self.cv1(x).chunk(3, 1))
        out1 = self.branch1(y[1])
        out2 = self.branch2(y[1])
        y.extend(m(y[-1]) for m in self.m)
        y[1] = out1
        y.append(out2)
        return self.att(self.cv2(torch.cat(y, 1)))

class DSConv(nn.Module):
    """The Basic Depthwise Separable Convolution."""

    def __init__(self, c_in, c_out, k=3, s=1, p=None, d=1, bias=False):
        super().__init__()
        if p is None:
            p = (d * (k - 1)) // 2
        self.dw = nn.Conv2d(
            c_in, c_in, kernel_size=k, stride=s,
            padding=p, dilation=d, groups=c_in, bias=bias
        )
        self.pw = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=bias)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return self.act(self.bn(x))

class DSBottleneck_SPAttention(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.add = shortcut and c1 == c2
        self.att = SPAttention(c2)
    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return self.att(x + y) if self.add else self.att(y)
class DSC3k_SPAttention(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_SPAttention(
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

class DSC3k2_SPAttention(C2f):
    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_SPAttention(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_SPAttention(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))


