import torch
import torch.nn as nn

# 论文：FFT-based Dynamic Token Mixer for Vision
# 论文地址：https://arxiv.org/pdf/2303.03932
#


import torch
import torch.nn as nn
from torch.fft import rfft2, irfft2
from collections.abc import Iterable

def to_2tuple(x):
    if isinstance(x, Iterable) and len(x) == 2:
        return tuple(x)
    return (x, x)

def resize_complex_weight(origin_weight, new_h, new_w):
    h, w, num_heads = origin_weight.shape[0:3]
    origin_weight = origin_weight.reshape(1, h, w, num_heads * 2).permute(0, 3, 1, 2)
    new_weight = torch.nn.functional.interpolate(
        origin_weight, size=(new_h, new_w), mode='bicubic', align_corners=True
    ).permute(0, 2, 3, 1).reshape(new_h, new_w, num_heads, 2)
    return new_weight

class StarReLU(nn.Module):
    def __init__(self, scale_value=1.0, bias_value=0.0,
                 scale_learnable=True, bias_learnable=True, inplace=False):
        super().__init__()
        self.relu = nn.ReLU(inplace=inplace)
        self.scale = nn.Parameter(scale_value * torch.ones(1), requires_grad=scale_learnable)
        self.bias = nn.Parameter(bias_value * torch.ones(1), requires_grad=bias_learnable)

    def forward(self, x):
        return self.scale * self.relu(x) ** 2 + self.bias

class Mlp(nn.Module):
    def __init__(self, dim, mlp_ratio=4, out_features=None,
                 act_layer=StarReLU, drop=0., bias=False):
        super().__init__()
        in_features = dim
        out_features = out_features or in_features
        hidden_features = int(mlp_ratio * in_features)
        drop_probs = to_2tuple(drop)

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

class DynamicFilter(nn.Module):
    def __init__(self, in_channels=3, expansion_ratio=2, reweight_expansion_ratio=0.25,
                 act1_layer=StarReLU, act2_layer=nn.Identity, bias=False,
                 num_filters=4, size=512, weight_resize=False):
        super().__init__()
        size = to_2tuple(size)
        self.size = size[0]
        self.filter_size = size[1] // 2 + 1
        self.num_filters = num_filters
        self.med_channels = int(expansion_ratio * in_channels)
        self.weight_resize = weight_resize

        self.pwconv1 = nn.Linear(in_channels, self.med_channels, bias=bias)
        self.act1 = act1_layer()
        self.reweight = Mlp(in_channels, reweight_expansion_ratio, num_filters * self.med_channels)
        self.complex_weights = nn.Parameter(
            torch.randn(self.size, self.filter_size, num_filters, 2, dtype=torch.float32) * 0.02
        )
        self.act2 = act2_layer()
        self.pwconv2 = nn.Linear(self.med_channels, in_channels, bias=bias)

        # 三个分支
        self.branch1 = nn.Conv2d(3, 16, kernel_size=1, stride=1)  # [2, 16, 512, 512]
        self.branch2 = nn.Conv2d(3, 32, kernel_size=1, stride=2)  # [2, 32, 256, 256]
        self.branch3 = nn.Conv2d(3, 64, kernel_size=1, stride=4)  # [2, 64, 128, 128]
        self.branch4 = nn.Conv2d(3, 128, kernel_size=1, stride=8)

    def forward(self, x):
        B, C, H, W = x.shape  # 输入大小 (B, C, H, W)

        # 调整维度为 (B, H, W, C) 以便使用 MLP
        x_perm = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        routeing = self.reweight(x_perm.mean(dim=(1, 2)))  # (B, num_filters * med_channels)
        routeing = routeing.view(B, self.num_filters, -1).softmax(dim=1)  # (B, num_filters, med_channels)

        # 通道处理
        x = self.pwconv1(x_perm)  # (B, H, W, med_channels)
        x = self.act1(x)

        # 进行频域变换
        x_freq = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')  # (B, H_freq, W_freq, med_channels)
        H_freq, W_freq = x_freq.shape[1], x_freq.shape[2]  # 获取频率维度大小

        # **裁剪 complex_weights 的大小**
        complex_weights = self.complex_weights[:H_freq, :W_freq, :, :]  # (H_freq, W_freq, num_filters, 2)
        complex_weights = torch.view_as_complex(complex_weights.contiguous())  # 转换为复数张量

        # 确保路由权重为复数类型
        routeing = routeing.to(torch.complex64)  # (B, num_filters, med_channels)

        # 计算权重
        weight = torch.einsum('bfc,hwf->bhwc', routeing, complex_weights)  # (B, H_freq, W_freq, med_channels)

        # 获取 weight 的频率大小
        _, H_weight, W_weight, _ = weight.shape
        # 对 x_freq 进行裁剪以匹配 weight 的大小

        x_freq = x_freq[:, :H_weight, :W_weight, :]
        if weight.shape[1:3] != x_freq.shape[1:3]:
            raise ValueError(f"Shape mismatch: weight {weight.shape}, x_freq {x_freq.shape}")
        # **逐元素乘法**
        x_freq = x_freq * weight  # (B, H_freq, W_freq, med_channels)

        # 还原到空间域
        x = torch.fft.irfft2(x_freq, s=(H, W), dim=(1, 2), norm='ortho')  # (B, H, W, med_channels)

        # 调整为 (B, C, H, W)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)

        # 通过最后的激活层和全连接层
        x = self.act2(x)
        x = self.pwconv2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # (B, C, H, W)




        # 三个分支输出
        out1 = self.branch1(x)  # [2, 16, 512, 512]
        out2 = self.branch2(x)  # [2, 32, 256, 256]
        out3 = self.branch3(x)  # [2, 64, 128, 128]
        out4 = self.branch4(x)

        return out1, out2, out3,out4

if __name__ == '__main__':
    input = torch.rand(2, 3, 512, 512)  # 输入 (B, C, H, W)
    block = DynamicFilter(3, size=512)  # 初始化 block
    output = block(input)
    x =block(input)
    print(x.shape)
