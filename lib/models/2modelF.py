import torch

import torch.nn as nn
import numpy as np
from torch.nn import functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_hid, height=200, width=200):
        super(PositionalEncoding, self).__init__()

        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(height, width, d_hid))

    def _get_sinusoid_encoding_table(self, height, width, d_hid):
        # 创建一个高为 height，宽为 width 的位置编码表
        def get_position_angle_vec_2d(h, w):
            # 使用正弦和余弦函数对每个位置进行编码
            return [
                (h / np.power(10000, 2 * (hid_j // 2) / d_hid)) if hid_j % 2 == 0 else
                (w / np.power(10000, 2 * (hid_j // 2) / d_hid)) for hid_j in range(d_hid)
            ]

        # 创建一个位置编码表，包含高度和宽度的组合
        sinusoid_table = np.array([
            [get_position_angle_vec_2d(i, j) for j in range(width)] for i in range(height)
        ])

        sinusoid_table[:, :, 0::2] = np.sin(sinusoid_table[:, :, 0::2])
        sinusoid_table[:, :, 1::2] = np.cos(sinusoid_table[:, :, 1::2])

        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def forward(self, x):
        # x.shape = (batch_size, channels, height, width)
        return x + self.pos_table[:, :, :x.size(2), :x.size(3)].clone().detach().to(torch.device('cuda'))
class TF_2D(nn.Module):
    def __init__(self, embedding_dim=1024, volumn_size=8, nhead=4, num_layers=8, method='TF'):
        super(TF_2D, self).__init__()
        self.embedding_dim = embedding_dim
        self.d_model = self.embedding_dim
        self.patch_dim = 8
        self.method = method
        self.scale_factor = volumn_size // self.patch_dim

        # 使用TransformerEncoderLayer处理2D数据
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=nhead,
                                                   batch_first=True, dim_feedforward=self.d_model * 4)
        self.fusion_block = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(p=0.1)
        self.avgpool = nn.AdaptiveAvgPool2d((self.patch_dim, self.patch_dim))  # 使用2D池化
        self.upsample = nn.Upsample(scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        if method == 'Token':
            self.fusion_token = nn.parameter.Parameter(torch.zeros((1, self.patch_dim ** 2, self.d_model)))

    def forward(self, all_content):
        n_modality = len(all_content)

        # 将特征图投影为 token
        token_content = self.project(all_content)
        position_enc = PositionalEncoding(self.d_model, token_content.size(1))

        # 使用TransformerEncoder处理
        out = self.fusion_block(self.dropout(position_enc(token_content)))
        atten_map = self.reproject(out, n_modality, self.method)
        return self.atten(all_content, atten_map, n_modality)

    def project(self, all_content):
        n_modality = len(all_content)
        token_content_in = None
        for i in range(n_modality):
            content = nn.AdaptiveAvgPool2d((1, 1))(all_content[i])  # 2D池化
            content = content.view(content.size(0), -1)  # 展平
            content = content.view(content.size(0), -1, self.embedding_dim)
            if i == 0:
                token_content_in = content
            else:
                token_content_in = torch.cat([token_content_in, content], dim=1)
        return token_content_in

    def reproject(self, atten_map, n_modality, method):
        n_patch = self.patch_dim ** 2  # 2D时使用patch_dim ** 2
        a_m0 = None
        for i in range(n_modality):
            atten_mapi = atten_map[:, n_patch*i : n_patch*(i+1), :].view(
                    atten_map.size(0),
                    self.patch_dim,
                    self.patch_dim,
                    self.embedding_dim,
                )

            atten_mapi = atten_mapi.permute(0, 3, 1, 2).contiguous()  # 修改为2D
            atten_mapi = self.upsample(atten_mapi).unsqueeze(dim=0)

            if a_m0 == None:
                a_m0 = atten_mapi
            else:
                a_m0 = torch.cat([a_m0, atten_mapi], dim=0)

        a_m = F.softmax(a_m0, dim=0)
        return a_m

    def atten(self, all_content, atten_map, n_modality):
        output = None
        for i in range(n_modality):
            a_m = atten_map[i, :, :, :]  # 适应2D的输入
            assert all_content[i].shape == a_m.shape, 'all_content and a_m cannot match!!'
            if output == None:
                output = all_content[i] * a_m
            else:
                output += all_content[i] * a_m
        return output

# 测试代码
if __name__ == '__main__':
    x1 = torch.rand(2, 3, 64, 64)  # 模拟一张RGB图像
    x2 = torch.rand(2, 3, 64, 64)  # 模拟另外一张RGB图像

    model = TF_2D(embedding_dim=256, volumn_size=8, nhead=4, num_layers=8, method='Token')
    output = model([x1, x2])  # 输入两个特征
    print(output.shape)
