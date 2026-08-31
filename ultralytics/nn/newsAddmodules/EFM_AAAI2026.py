import torch
import torch.nn as nn
from ultralytics.nn.modules import C3, C2f
__all__ = ['EFM','DSC3k2_EFM']

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x
class EFM(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(EFM, self).__init__()
        self.relu = nn.ReLU(True)

        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            # BasicConv2d(out_channel, out_channel, 3, padding=1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )

        self.branch2Cov = BasicConv2d(in_channel, out_channel, 1)
        self.branch2 = nn.Sequential(
            # BasicConv2d(out_channel, out_channel, 5, padding=2),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )

        self.branch3Cov = BasicConv2d(in_channel, out_channel, 1)
        self.branch3 = nn.Sequential(
            # BasicConv2d(out_channel, out_channel, 7, padding=3),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )

        self.branch3_2 = nn.Sequential(
            BasicConv2d(out_channel, out_channel, 1),
        )

        self.conv_cat = BasicConv2d(4 * out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2Cov(x) + x1
        x2 = self.branch2(x2)
        x3 = self.branch3Cov(x) + x2
        x3 = self.branch3(x3)
        x3 = self.branch3_2(x3)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), dim=1))
        x = self.relu(x_cat + self.conv_res(x))
        return x

class DSC3k_EFM(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                EFM(c_,c_)
                for _ in range(n)
            )
        )
class DSC3k2_EFM(C2f):
    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_EFM(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList( EFM(self.c,self.c) for _ in range(n))



# ################################################ Net ###############################################
# class Net(nn.Module):
#     def __init__(self):
#         super(Net, self).__init__()
#         path = './model/pvt_v2_b2.pth'
#         save_model = torch.load(path)
#         model_dict = self.bkbone.state_dict()
#         state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
#         model_dict.update(state_dict)
#         self.bkbone.load_state_dict(model_dict)
#
#         self.conv_block = Conv_Block(64)
#
#         self.ef = nn.ModuleList([
#             EF(64, 64),
#             EF(128, 64),
#             EF(320, 64),
#             EF(512, 64)
#         ])
#
#         self.cf = nn.ModuleList([
#             contextfeature(64),
#             contextfeature(64),
#             contextfeature(64)
#         ])
#
#         self.head = nn.ModuleList([
#             nn.Conv2d(64, 1, 1),
#             nn.Conv2d(64, 1, 1),
#             nn.Conv2d(64, 1, 1)
#         ])
#
#         self.gf_ca = nn.ModuleList([
#             GFM_CoordAtt(64),
#             GFM_CoordAtt(64),
#             GFM_CoordAtt(64),
#             GFM_CoordAtt(64)
#         ])
#
#         self.initialize()
#
#     def forward(self, x, fg, bg, shape=None, epoch=None):
#
#         shape = x.size()[2:] if shape is None else shape
#         bk_stage2, bk_stage3, bk_stage4, bk_stage5 = self.bkbone(x)
#
#         f2 = self.ef[0](bk_stage2)
#         f3 = self.ef[1](bk_stage3)
#         f4 = self.ef[2](bk_stage4)
#         f5 = self.ef[3](bk_stage5)
#
#         f2_ca = self.gf_ca[0](f2, fg, bg)
#         f3_ca = self.gf_ca[1](f3, fg, bg)
#         f4_ca = self.gf_ca[2](f4, fg, bg)
#         f5_ca = self.gf_ca[3](f5, fg, bg)
#
#         fu45 = self.cf[0](f4_ca, f5_ca)
#         fu345 = self.cf[1](f3_ca, fu45)
#         fu2345 = self.cf[2](f2_ca, fu345)
#
#         out0 = F.interpolate(self.head[0](fu2345), size=shape, mode='bilinear', align_corners=False)
#         out1 = F.interpolate(self.head[1](fu345), size=shape, mode='bilinear', align_corners=False)
#         out2 = F.interpolate(self.head[2](fu45), size=shape, mode='bilinear', align_corners=False)
#
#         return out0, None, out1, out2
