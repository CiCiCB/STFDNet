import torch
import torch.nn as nn

class AFF(nn.Module):
    '''
    多特征融合 AFF
    支持三个特征的输入，最后输出一个融合后的特征
    '''

    def __init__(self, channels, r=4):
        super(AFF, self).__init__()
        inter_channels = int(channels // r)  # 动态计算inter_channels

        # Local attention branch
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        # Global attention branch
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        # Sigmoid activation for attention weighting
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2, x3):
        '''
        x1, x2, x3 是三个输入特征
        '''
        # 对每个特征分别进行局部和全局注意力操作
        xl1 = self.local_att(x1)  # Local attention on x1
        xl2 = self.local_att(x2)  # Local attention on x2
        xl3 = self.local_att(x3)  # Local attention on x3

        xg1 = self.global_att(x1)  # Global attention on x1
        xg2 = self.global_att(x2)  # Global attention on x2
        xg3 = self.global_att(x3)  # Global attention on x3

        # 将局部和全局特征相加
        xlg1 = xl1 + xg1  # Combine local and global features for x1
        xlg2 = xl2 + xg2  # Combine local and global features for x2
        xlg3 = xl3 + xg3  # Combine local and global features for x3

        # 使用 sigmoid 获取加权系数
        wei1 = self.sigmoid(xlg1)  # Attention weights for x1
        wei2 = self.sigmoid(xlg2)  # Attention weights for x2
        wei3 = self.sigmoid(xlg3)  # Attention weights for x3

        # 对三个特征进行加权融合
        # 最终将三个加权融合后的特征进行加权合成一个输出
        xo = 2 * x1 * wei1 + 2 * x2 * (1 - wei1) + 2 * x3 * (1 - wei1)  # Fusion for x1
        xo += 2 * x2 * wei2 + 2 * x1 * (1 - wei2) + 2 * x3 * (1 - wei2)  # Fusion for x2
        xo += 2 * x3 * wei3 + 2 * x1 * (1 - wei3) + 2 * x2 * (1 - wei3)  # Fusion for x3

        # 返回加权融合后的最终输出
        return xo


# 测试
if __name__ == '__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = "0"
    device = torch.device("cuda:0")

    # 输入是动态通道数
    x1, x2, x3 = torch.ones(8, 128, 32, 32).to(device), torch.ones(8, 128, 32, 32).to(device), torch.ones(8, 128, 32, 32).to(device)
    channels = x1.shape[1]

    model = AFF(channels=channels)
    model = model.to(device).train()
    output = model(x1, x2, x3)
    print(output.shape)
