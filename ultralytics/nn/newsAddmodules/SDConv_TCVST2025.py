import torch
import torch.nn as nn
import torch.nn.functional as F


class DFL(nn.Module):
    def __init__(self, use_cuda=True, in_channels=256, out_channels=256, num_branch=4):  # 4,10,2
        super(DFL, self).__init__()
        assert in_channels % 4 == 0
        self.key_channel = in_channels // 4
        self.padding = 1
        self.kernel_size = 3
        self.in_planes = in_channels
        self.num_branch = num_branch
        self.query = nn.Sequential(nn.Conv2d(in_channels+2, in_channels*2, kernel_size=1, padding=0),
                                   nn.ReLU(True),
                                   nn.Conv2d(in_channels*2, self.key_channel, kernel_size=1, padding=0),
                                   nn.ReLU(True))


        self.memory_key = nn.Conv2d(self.key_channel, self.num_branch, kernel_size=1, padding=0, bias=False)
        self.memory_value = nn.ModuleList(
            [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1) for _ in range(self.num_branch)])

        if use_cuda:
            self.memory_key = self.memory_key.cuda()
            self.memory_value = self.memory_value.cuda()
            self.query = self.query.cuda()

        self.scale = torch.tensor([1.0, 1.0])
    def dynamic_conv2d(self, x, aggregate_weight, aggregate_bias):
        batch_size, in_planes, height, width = x.size()
        x = x.reshape(1, -1, height, width)

        output = F.conv2d(x, weight=aggregate_weight, bias=aggregate_bias, padding=self.padding, groups=batch_size)
        output = output.reshape(batch_size, -1, output.size(-2), output.size(-1))
        return output

    def forward(self, x, y):
        batch_size, in_planes, height, width = x.size()
        scale = self.scale
        flag = True
        if flag:
            scale_h = torch.ones(1, 1).to(x.device) * scale[0]
            scale_w = torch.ones(1, 1).to(x.device) * scale[1]
            scale_info = torch.cat([scale_h,scale_w],dim=1).repeat(batch_size, 1).unsqueeze(-1).unsqueeze(-1)
        else:
            scale = scale.reshape(batch_size, 1)
            scale_info = scale.repeat(1,2).unsqueeze(-1).unsqueeze(-1)


        x = x + self.memory_value[0](x)
        y = y + self.memory_value[0](y)

        global_x = F.adaptive_avg_pool2d(x, (1, 1))
        global_y = F.adaptive_avg_pool2d(y, (1, 1))

        query = self.query(torch.cat([(global_x + global_y),scale_info],dim=1))


        memory_key = self.memory_key.weight  # K, C//32
        memory_key = memory_key.view(-1, self.num_branch)  # C//32, K
        softmax_attention = torch.mm(query[:, :, 0, 0], memory_key)  # B, H, W, K

        softmax_attention = F.softmax(softmax_attention / 20, dim=1).view(x.size(0), -1)


        weight = self.memory_value[0].weight.unsqueeze(0)
        for i in range(1, self.num_branch):
            weight = torch.cat((weight, self.memory_value[i].weight.unsqueeze(0)), dim=0)
        weight = weight.view(self.num_branch, -1)

        #
        aggregate_weight = torch.mm(softmax_attention, weight).view(-1, self.in_planes, self.kernel_size,
                                                                    self.kernel_size)

        bias = self.memory_value[0].bias.unsqueeze(0)
        for i in range(1, self.num_branch):
            bias = torch.cat((bias, self.memory_value[i].bias.unsqueeze(0)), dim=0)
        bias = bias.view(self.num_branch, -1)
        # bias = self.memory_value.bias.view(self.num_branch, -1)
        aggregate_bias = torch.mm(softmax_attention, bias).view(-1)

        x = self.dynamic_conv2d(x, aggregate_weight, aggregate_bias) + x
        y = self.dynamic_conv2d(y, aggregate_weight, aggregate_bias) + y
        return x, y

# 创建DFL实例
dfl = DFL(use_cuda=False)

# 模拟输入数据
batch_size = 8
in_channels = 256
out_channels = 256
height = 64
width = 64
x = torch.randn(batch_size, in_channels, height, width)
y = torch.randn(batch_size, in_channels, height, width)
flag = True  # 表示是否使用缩放信息

# 运行DFL模块
x_out, y_out = dfl(x, y)

print(f"x_out shape: {x_out.shape}")
print(f"y_out shape: {y_out.shape}")