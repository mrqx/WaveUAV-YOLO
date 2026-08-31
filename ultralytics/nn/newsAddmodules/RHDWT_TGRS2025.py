import torch.nn as nn
import torch
from pytorch_wavelets import DWTForward
__add__ = ['RHDWT']
class single_conv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(single_conv, self).__init__()
        self.s_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.LeakyReLU(inplace=True),
        )
    def forward(self, x):
        x = self.s_conv(x)
        return x
class RHDWT(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(RHDWT, self).__init__()
        self.DWT = DWTForward(J=1, wave='haar')  # Discrete Wavelet Transform
        self.dconv_encode = single_conv(in_ch*4, out_ch)  # Convolution block
        self.identety = nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=2, padding=1)

    def _transformer(self, DMT1_yl, DMT1_yh):
        list_tensor = []
        a = DMT1_yh[0]  # Access high-frequency component
        list_tensor.append(DMT1_yl)  # Low-frequency component
        for i in range(3):
            list_tensor.append(a[:, :, i, :, :])
        return torch.cat(list_tensor, 1)

    def forward(self, x):
        DMT1_yl, DMT1_yh = self.DWT(x)  # Apply DWT
        DMT1 = self._transformer(DMT1_yl, DMT1_yh)
        x0 = self.dconv_encode(DMT1)
        res1 = self.identety(x)
        out = torch.add(x0, res1)
        return out
