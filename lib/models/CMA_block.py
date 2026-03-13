import math

import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F
# 论文：M2TR: Multi-modal Multi-scale Transformers for Deepfake Detection
# 论文地址：https://arxiv.org/pdf/2104.09770
class CMA_Block(nn.Module):
    def __init__(self, in_channel, hidden_channel, out_channel, block_size=8):
        super(CMA_Block, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channel, hidden_channel, kernel_size=1, stride=1, padding=0
        )
        self.conv2 = nn.Conv2d(
            in_channel, hidden_channel, kernel_size=1, stride=1, padding=0
        )
        self.conv3 = nn.Conv2d(
            in_channel, hidden_channel, kernel_size=1, stride=1, padding=0
        )

        self.scale = hidden_channel ** -0.5

        self.conv4 = nn.Sequential(
            nn.Conv2d(
                hidden_channel, out_channel, kernel_size=1, stride=1, padding=0
            ),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.block_size = block_size

    def forward(self, rgb, freq):
        _, _, h, w = rgb.size()

        q = self.conv1(rgb)
        k = self.conv2(freq)
        v = self.conv3(freq)

        # 分块操作：按块大小分割特征图
        block_size = self.block_size
        q_blocks = q.unfold(2, block_size, block_size).unfold(3, block_size, block_size)  # [B, C, num_h, num_w, block_size, block_size]
        k_blocks = k.unfold(2, block_size, block_size).unfold(3, block_size, block_size)
        v_blocks = v.unfold(2, block_size, block_size).unfold(3, block_size, block_size)

        # Reshape blocks for attention calculation
        B, C, num_h, num_w, _, _ = q_blocks.size()
        q_blocks = q_blocks.reshape(B, C, num_h * num_w, -1).transpose(-2, -1)  # [B, num_blocks, block_size^2, C]
        k_blocks = k_blocks.reshape(B, C, num_h * num_w, -1)  # [B, num_blocks, C, block_size^2]
        v_blocks = v_blocks.reshape(B, C, num_h * num_w, -1).transpose(-2, -1)  # [B, num_blocks, block_size^2, C]

        # 局部注意力计算
        attn = torch.matmul(q_blocks, k_blocks) * self.scale  # [B, num_blocks, block_size^2, block_size^2]
        m = attn.softmax(dim=-1)
        z_blocks = torch.matmul(m, v_blocks)  # [B, num_blocks, block_size^2, C]

        # 恢复块为完整特征图
        z_blocks = z_blocks.transpose(-2, -1).reshape(B, C, num_h, num_w, block_size, block_size)
        z = z_blocks.permute(0, 1, 2, 4, 3, 5).reshape(B, C, h, w)  # [B, C, H, W]

        output = rgb + self.conv4(z)

        return output



if __name__ == '__main__':
    in_channel = 64
    hidden_channel = 32
    out_channel = 64
    h = 64
    w = 64

    block = CMA_Block(in_channel, hidden_channel, out_channel)

    rgb_input = torch.rand(2, in_channel, h, w)
    freq_input = torch.rand(2, in_channel, h, w)

    output = block(rgb_input, freq_input)

    print("RGB Input size:", rgb_input.size())
    print("Freq Input size:", freq_input.size())
    print("Output size:", output.size())