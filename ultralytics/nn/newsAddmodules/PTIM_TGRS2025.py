import torch
import torch.nn as nn
from timm.models.layers import  trunc_normal_,DropPath
from ultralytics.nn.modules import Conv, C3, C2f
from ultralytics.nn.modules.block import C3AH, FuseModule, DSC3k, DSBottleneck, DSConv
__all__ = ['PTIM','DSC3k2_PTIM','HyperACE_PTIM']
class Partial_conv3(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim_conv3 = dim // 4
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False)
    def forward(self, x):
        # for training/inference
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        x = torch.cat((x1, x2), 1)
        return x
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class RelativePosition(nn.Module):
    def __init__(self, num_units, max_relative_position):  # 嵌入向量维度，相对位置编码中允许的最大相对距离
        super().__init__()
        self.num_units = num_units
        self.max_relative_position = max_relative_position
        self.embeddings_table = nn.Parameter(torch.Tensor(max_relative_position * 2 + 1, num_units))
        nn.init.xavier_uniform_(self.embeddings_table)
        trunc_normal_(self.embeddings_table, std=.02)
    def forward(self, length_q, length_k):
        range_vec_q = torch.arange(length_q)
        range_vec_k = torch.arange(length_k)
        distance_mat = range_vec_k[None, :] - range_vec_q[:, None]
        distance_mat_clipped = torch.clamp(distance_mat, -self.max_relative_position, self.max_relative_position)
        final_mat = distance_mat_clipped + self.max_relative_position
        final_mat = torch.LongTensor(final_mat)
        embeddings = self.embeddings_table[final_mat]
        return embeddings
class GRN(nn.Module):
    """ GRN (Global Response Normalization) layer
    """

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x

class MLPC(nn.Module):
    def __init__(self, in_channel, alpha, use_dropout=False, drop_rate=0):
        super().__init__()
        self.use_dropout = use_dropout
        self.conv_77 = nn.Conv2d(in_channel, in_channel, 7, 1, 3, groups=in_channel, bias=False)
        self.layer_norm = nn.LayerNorm(in_channel)
        self.fc1 = nn.Linear(in_channel, alpha * in_channel)
        self.activation = nn.GELU()
        self.drop = nn.Dropout(drop_rate)
        self.fc2 = nn.Linear(alpha * in_channel, in_channel)
        self.grn = GRN(3 * in_channel)
    def forward(self, x):
        N, C, H, W = x.shape
        x = self.conv_77(x)
        x = x.permute(0, 2, 3, 1)
        x = self.layer_norm(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.grn(x)
        x = self.fc2(x)
        x = x.permute(0, 3, 1, 2)
        return x

class PTIM(nn.Module):
    def __init__(self, channels, HW,alpha=3, use_dropout=False, drop_rate=0):
        super().__init__()
        H=W=HW
        self.channels = channels
        self.activation = nn.GELU()
        self.BN = nn.BatchNorm2d(channels // 2)

        if channels % 64 == 0:
            patch = 2
        else:
            patch = 4  # 如果通道是64的整数倍，patch=2，其他patch=4

        self.ratio = 1
        self.C = int(channels * 0.5 / patch)
        self.chan = self.ratio * self.C
        # 这行代码首先将channels乘以0.5，然后除以patch，得到的结果再通过int()函数转换为整数，结果被赋值给类的C属性。
        self.proj_h = nn.Conv2d(H * self.C, self.chan * H, (1, 3), stride=1, padding=(0, 1), groups=self.C, bias=True)
        self.proj_w = nn.Conv2d(self.C * W, self.chan * W, (1, 3), stride=1, padding=(0, 1), groups=self.C, bias=True)
        self.fuse_h = nn.Conv2d(channels, channels // 2, (1, 1), (1, 1), bias=False)
        self.fuse_w = nn.Conv2d(channels, channels // 2, (1, 1), (1, 1), bias=False)
        self.mlp = nn.Sequential(nn.Conv2d(channels, channels, 1, 1, bias=True), nn.BatchNorm2d(channels), nn.GELU())
        dim = channels // 2
        # 对x2的操作
        self.fc_h = nn.Conv2d(dim, dim, (3, 7), stride=1, padding=(1, 7 // 2), groups=dim,
                              bias=False)  # 这意味着卷积核的高度是3，宽度是7，表明这个卷积层可能专注于处理水平的空间模式。
        self.fc_w = nn.Conv2d(dim, dim, (7, 3), stride=1, padding=(7 // 2, 1), groups=dim,
                              bias=False)  # 这意味着卷积核的高度是7，宽度是3，表明这个卷积层可能专注于处理垂直的空间模式。

        self.reweight = Mlp(dim, dim // 2, dim * 3)  # 输入层维度，中间层，输出层维度

        self.fuse = nn.Conv2d(channels, channels, (1, 1), (1, 1), bias=False)
        self.fuse1 = nn.Conv2d(channels * 2, channels, (1, 1), (1, 1), bias=False)
        self.relate_pos_h = RelativePosition(channels // 2, H)
        self.relate_pos_w = RelativePosition(channels // 2, W)

        self.MLPC = MLPC(channels // 2, alpha, use_dropout, drop_rate)
        drop_rate = 0.1
        self.drop_path = DropPath(drop_rate) if drop_rate > 0. else nn.Identity()

        self.Pc = Partial_conv3(channels)

        self.pw = nn.Sequential(
                    nn.Conv2d(channels, channels, 1, 1, 0),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(True),  # PW Conv

                    nn.Conv2d(channels, channels, 1, 1, 0),
                    nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        N, C, H, W = x.shape  # 将x分为四个维度NCHW
        x = self.mlp(x)  # 学习特征间复杂的非线性关系。这里self.mlp对输入进行了变换，学习了更高层的特征表示。PS.就是一个1x1卷积没有改变通道数。
        x = self.pw(x)
        x_1 = x[:, :C // 2, :, :]
        x_2 = x[:, C // 2:, :, :]
        # 将x沿通道维度分成两部分
        x_1 = self.MLP_h(x_1)
        x_2 = self.MLP_w(x_2)
        x = self.fuse(torch.cat([x_1, x_2], dim=1)) + x  # cat起来
        # #print(x.shape)
        return x

    def MLP_h(self, x):
        N, C, H, W = x.shape    #8 40 64 64
        pos_h = self.relate_pos_h(H, W).unsqueeze(0).permute(0, 3, 1, 2)   #1 40 64 64
        C1 = int(C / self.C)

        x_h = x + pos_h  #8 40 64 64

        x_h = x_h.view(N, C1, self.C, H, W)  # N C1 C2 H W     8 40 64 64   --  8 2 20 64 64原来的每个通道现在被分组为小组，每组有8个通道，总共有8组。

        x_h = x_h.permute(0, 1, 3, 2, 4).contiguous().view(N, C1, H, self.C * W)  # N C1 H WC2   8 2 64 1280

        x_h = self.proj_h(x_h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)   # 1x3的卷积处理 N C1 H WC2  后再排回N C H W    8 2 64 1280
        x_h = self.proj_h(x_h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1) + x_h  # 1x3的卷积处理 N C1 H WC2  后再排回N C H W    8 2 64 1280

        x_h = x_h.view(N, C1, H, self.C, W).permute(0, 1, 3, 2, 4).contiguous().view(N, C, H, W)  # N C1 C2 H W

        x = self.fuse_h(torch.cat([x_h, x], dim=1))
        x = self.activation(self.BN(x))
        x = x + self.drop_path(self.MLPC(x))
        return x

    def MLP_w(self, x):
        N, C, H, W = x.shape  # 8 40 64 64
        pos_w = self.relate_pos_w(H, W).unsqueeze(0).permute(0, 3, 1, 2)  # 1 40 64 64
        C1 = int(C / self.C)
        x_w = x + pos_w  # 8 40 64 64
        x_w = x_w.view(N, C1, self.C, H,W)  # N C1 C2 H W     8 40 64 64   --  8 2 20 64 64原来的每个通道现在被分组为小组，每组有8个通道，总共有8组。
        x_w = x_w.permute(0, 1, 3, 2, 4).contiguous().view(N, C1, self.C * H,  W)  # N C1 H WC2   8 2 64 1280
        x_w = self.proj_w(x_w.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)  # 1x3的卷积处理 N C1 H WC2  后再排回N C H W    8 2 64 1280
        x_w = self.proj_w(x_w.permute(0, 2, 1, 3)).permute(0, 2, 1, 3) + x_w # 1x3的卷积处理 N C1 H WC2  后再排回N C H W    8 2 64 1280
        x_w = x_w.view(N, C1, H, self.C, W).permute(0, 1, 3, 2, 4).contiguous().view(N, C, H, W)  # N C1 C2 H W
        x_w = self.fuse_h(torch.cat([x_w, x], dim=1))
        x = self.activation(self.BN(x_w))
        x = x + self.drop_path(self.MLPC(x))
        return x

#YOLOV13改进
class HyperACE_PTIM(nn.Module):
    def __init__(self, c1, c2, n=1, num_hyperedges=8, dsc3k=True, shortcut=False, e1=0.5, e2=1, context="both",HW=40,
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
        self.att = PTIM(c2,HW=HW)

    def forward(self, X):
        x = self.fuse(X)
        y = list(self.cv1(x).chunk(3, 1))
        out1 = self.branch1(y[1])
        out2 = self.branch2(y[1])
        y.extend(m(y[-1]) for m in self.m)
        y[1] = out1
        y.append(out2)
        return self.att(self.cv2(torch.cat(y, 1)))

class DSBottleneck_PTIM(nn.Module):
    def __init__(self, c1, c2, HW=40,shortcut=True, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.add = shortcut and c1 == c2
        self.att = PTIM(c2,HW)
    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return self.att(x + y) if self.add else self.att(y)

class DSC3k_PTIM(C3):
    def __init__( self,c1,c2,n=1,HW=40,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_PTIM(
                    c_, c_,
                    HW=HW,
                    shortcut=shortcut,
                    e=1.0,
                    k1=k1,
                    k2=k2,
                    d2=d2
                )
                for _ in range(n)
            )
        )

class DSC3k2_PTIM(C2f):
    def __init__(self,c1,c2,n=1,HW=40,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_PTIM(self.c, self.c,n=2,HW=HW,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_PTIM(self.c, self.c,HW=HW,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
