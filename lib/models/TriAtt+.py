
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, relu=False, bn=False, bias=False):
        super(BasicConv, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes) if bn else None
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat([torch.max(x, 1, keepdim=True)[0], torch.mean(x, 1, keepdim=True)], dim=1)


class AttentionGate(nn.Module):
    def __init__(self, kernel_size=7):
        super(AttentionGate, self).__init__()
        self.compress = ZPool()
        self.conv = BasicConv(2, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)

    def forward(self, x):
        x_compress = self.compress(x)
        scale = torch.sigmoid(self.conv(x_compress))
        return x * scale


class TripletAttention(nn.Module):
    def __init__(self, use_cw=True, use_hc=True, use_hw=True):
        super(TripletAttention, self).__init__()
        self.use_cw = use_cw
        self.use_hc = use_hc
        self.use_hw = use_hw

        if use_cw:
            self.cw = AttentionGate()
        if use_hc:
            self.hc = AttentionGate()
        if use_hw:
            self.hw = AttentionGate()

        # 引入可学习的权重参数
        self.weight_cw = nn.Parameter(torch.ones(1)) if use_cw else None
        self.weight_hc = nn.Parameter(torch.ones(1)) if use_hc else None
        self.weight_hw = nn.Parameter(torch.ones(1)) if use_hw else None

    def forward(self, x):
        outputs = []
        weights = []

        # 计算每个分支的输出，并存储结果和权重
        if self.use_cw:
            x_perm1 = x.permute(0, 2, 1, 3).contiguous()
            outputs.append(self.cw(x_perm1).permute(0, 2, 1, 3))
            weights.append(self.weight_cw)

        if self.use_hc:
            x_perm2 = x.permute(0, 3, 2, 1).contiguous()
            outputs.append(self.hc(x_perm2).permute(0, 3, 2, 1))
            weights.append(self.weight_hc)

        if self.use_hw:
            outputs.append(self.hw(x))
            weights.append(self.weight_hw)

        # 使用 softmax 标准化权重
        weights = torch.stack(weights)
        weights = F.softmax(weights, dim=0)

        # 将各分支输出进行加权融合
        x_out = sum(w * o for w, o in zip(weights, outputs))

        return x_out


# 输入 B C H W,  输出 B C H W
if __name__ == '__main__':
    input = torch.randn(3, 32, 64, 64)
    triplet = TripletAttention()
    output = triplet(input)
    print(output.shape)