import torch
import torch.nn as nn
import torch.nn.functional as F
class ConvBlock(torch.nn.Module):
    def __init__(self, input_size, output_size, kernel_size=3, stride=1, padding=1, bias=True, activation='prelu', norm=None):
        super(ConvBlock, self).__init__()
        self.conv = torch.nn.Conv2d(input_size, output_size, kernel_size, stride, padding, bias=bias)

        self.norm = norm
        if self.norm =='batch':
            self.bn = torch.nn.BatchNorm2d(output_size)
        elif self.norm == 'instance':
            self.bn = torch.nn.InstanceNorm2d(output_size)

        self.activation = activation
        if self.activation == 'relu':
            self.act = torch.nn.ReLU(True)
        elif self.activation == 'prelu':
            self.act = torch.nn.PReLU()
        elif self.activation == 'lrelu':
            self.act = torch.nn.LeakyReLU(0.2, True)
        elif self.activation == 'tanh':
            self.act = torch.nn.Tanh()
        elif self.activation == 'sigmoid':
            self.act = torch.nn.Sigmoid()

    def forward(self, x):

        if self.norm is not None:
            out = self.bn(self.conv(x))
        else:
            out = self.conv(x)
        if self.activation is not None:
            return self.act(out)
        else:
            return out

# 使用这个RNN卷积操作会变快一些
class ConvRNN(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size, num_layers=1):
        """
        ConvRNN 模块，支持输入形状为 (B, N, C, H, W)
        Args:
            input_channels (int): 输入的通道数 C
            hidden_channels (int): 隐藏状态的通道数
            kernel_size (int): 卷积核大小
            num_layers (int): RNN 的层数
        """
        super(ConvRNN, self).__init__()
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels

        self.rnn_cells = nn.ModuleList([
            nn.Conv2d(input_channels if i == 0 else hidden_channels,
                      hidden_channels,
                      kernel_size,
                      padding=kernel_size // 2) for i in range(num_layers)
        ])

        self.activation = nn.Tanh()  # 可改为其他激活函数，如 ReLU 或 LeakyReLU

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入张量，形状为 (B, N, C, H, W)
        Returns:
            torch.Tensor: 输出张量，形状为 (B, H, W, hidden_channels)
        """
        B, N, C, H, W = x.size()
        h_t = torch.zeros(B, self.hidden_channels, H, W, device=x.device)

        for t in range(N):  # 遍历时间维度
            for layer in range(self.num_layers):
                h_t = self.activation(self.rnn_cells[layer](x[:, t] if layer == 0 else h_t))

        return h_t
class ConvGRU(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size, num_layers=1):
        """
        ConvGRU 模块，支持输入形状为 (B, N, C, H, W)
        Args:
            input_channels (int): 输入的通道数 C
            hidden_channels (int): 隐藏状态的通道数
            kernel_size (int): 卷积核大小
            num_layers (int): GRU 的层数
        """
        super(ConvGRU, self).__init__()
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels

        self.gru_cells = nn.ModuleList([ConvGRUCell(input_channels if i == 0 else hidden_channels,
                                                    hidden_channels,
                                                    kernel_size) for i in range(num_layers)])

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入张量，形状为 (B, N, C, H, W)
        Returns:
            torch.Tensor: 输出张量，形状为 (B, N, hidden_channels, H, W)
        """
        B, N, C, H, W = x.size()
        h_t = torch.zeros(B, self.hidden_channels, H, W, device=x.device)

        output = []
        for t in range(N):  # 遍历时间维度
            for layer in range(self.num_layers):
                h_t = self.gru_cells[layer](x[:, t] if layer == 0 else h_t, h_t)

            output.append(h_t)

        return torch.stack(output, dim=1)


class ConvGRUCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size):
        super(ConvGRUCell, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size

        self.reset_gate = nn.Conv2d(input_channels + hidden_channels, hidden_channels,
                                    kernel_size, padding=kernel_size // 2)
        self.update_gate = nn.Conv2d(input_channels + hidden_channels, hidden_channels,
                                     kernel_size, padding=kernel_size // 2)
        self.new_gate = nn.Conv2d(input_channels + hidden_channels, hidden_channels,
                                  kernel_size, padding=kernel_size // 2)

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=1)

        r = torch.sigmoid(self.reset_gate(combined))
        z = torch.sigmoid(self.update_gate(combined))
        n = torch.tanh(self.new_gate(combined) * r)

        h_next = (1 - z) * n + z * h
        return h_next
class TDM_S(nn.Module):
    def __init__(self, nframes, apha=0.5, belta=0.5, nres_b=1):
        super(TDM_S, self).__init__()

        self.nframes = nframes
        self.apha = apha
        self.belta = belta
        base_filter = 128  # bf

        # 用于将输入的每个特征调整到 (4, 128, 512, 512)
        self.adjust_input = nn.ModuleList([
            nn.Conv2d(16, 128, 3, 1, 1),  # 将[4, 16, 512, 512]调整到[4, 128, 512, 512]
            nn.Conv2d(16, 128, 3, 1, 1),
            nn.Conv2d(16, 128, 3, 1, 1),
            nn.Conv2d(16, 128, 3, 1, 1),
            nn.Conv2d(16, 128, 3, 1, 1),
        ])

        self.feat_diff = ConvBlock(128, 64, 3, 1, 1, activation='prelu', norm=None)
        self.conv1 = ConvBlock((self.nframes - 1) * 64, base_filter, 3, 1, 1, activation='prelu', norm=None)


        # Res-Block1, h*w*bf --> h*w*64
        modules_body1 = [
            ResnetBlock(base_filter, kernel_size=3, stride=1, padding=1, bias=True, activation='prelu', norm=None)
            for _ in range(nres_b)]
        modules_body1.append(ConvBlock(base_filter, 128, 3, 1, 1, activation='prelu', norm=None))
        self.res_feat1 = nn.Sequential(*modules_body1)

        # Res-Block2, h*w*bf --> H*W*64
        modules_body2 = [
            ResnetBlock(base_filter, kernel_size=3, stride=1, padding=1, bias=True, activation='prelu', norm=None)
            for _ in range(nres_b)]
        modules_body2.append(ConvBlock(base_filter, 128, 3, 1, 1, activation='prelu', norm=None))
        self.res_feat2 = nn.Sequential(*modules_body2)

        # Adding an RNN to capture temporal dynamics
        self.rnn = ConvGRU(64,128,3,1)

        self.avg_diff = nn.AvgPool2d(kernel_size=2, stride=2)

        self.branch1 = nn.Conv2d(128, 16, kernel_size=3, stride=1, padding=1)  # 输出 (4, 16, 512, 512)
        self.branch2 = nn.Conv2d(128, 32, kernel_size=3, stride=2, padding=1)  # 输出 (4, 32, 256, 256)
        self.branch3 = nn.Conv2d(128, 64, kernel_size=3, stride=4, padding=1)  # 输出 (4, 64, 128, 128)

        # 1x1卷积，用于降维
        self.conv_rnn_input = nn.Conv2d(base_filter, 64, kernel_size=1, stride=1)

    def forward(self, feats):
        # 然后对每个特征进行插值调整尺寸
        feats = [
            self.adjust_input[i](feat)  # 保持原尺寸，不再进行插值调整
            for i, feat in enumerate(feats)
        ]

        frame_list = feats
        rgb_diff = [frame_list[i] - frame_list[i + 1] for i in range(self.nframes - 1)]
        rgb_diff = torch.stack(rgb_diff, dim=1)  # [B, N-1, C, H, W]

        B, N, C, H, W = rgb_diff.size()

        # 特征提取



        lr_f0 = feats[-1]
        diff_f = self.feat_diff(rgb_diff.view(-1, C, H, W))  # 提取特征差异
        down_diff_f = self.avg_diff(diff_f).view(B, N, -1, H // 2, W // 2)

        # 时间维度展开到通道维度
        stack_diff = torch.cat([down_diff_f[:, j, :, :, :] for j in range(N)], dim=1)
        stack_diff1 = stack_diff
        stack_diff = self.conv1(stack_diff)  # 卷积操作
        # 截取最后3个时间步
        stack_diff1 = stack_diff1[:, -3:, :, :, :]  # shape: (B, 3, C, H, W)

        # 如果需要送入 RNN，并假设 RNN 输入维度为 (B, T, C*H*W)，则先 reshape
        B, T, C, H, W = stack_diff1.shape
        stack_diff1 = stack_diff1.view(B, T, C * H * W)  # shape: (B, T, C*H*W)

        # 输入 RNN
        rnn_out = self.rnn(stack_diff1)
        # 提取最后一个时间步的输出
        last_timestep = rnn_out[:, -1, :, :, :]  # 形状为 (B, C, H, W)

        # 对最后一个时间步进行插值操作
        last_timestep_resized = F.interpolate(last_timestep, size=(H, W), mode='bilinear', align_corners=True)


        up_diff1 = self.res_feat1(stack_diff)
        up_diff1 = F.interpolate(up_diff1, scale_factor=2, mode='bilinear', align_corners=True)

        up_diff2 = F.interpolate(stack_diff, scale_factor=2, mode='bilinear', align_corners=True)

        compen_lr = self.apha * lr_f0 + self.belta * up_diff2
        compen_lr = self.res_feat2(compen_lr)
        compen_lr = self.apha * compen_lr + self.belta * up_diff1

        # Combine RNN output with compensated features
        compen_lr += last_timestep_resized

        # 输出为三个特征图，分别为 (4, 16, 512, 512), (4, 32, 256, 256), (4, 64, 128, 128)
        x = compen_lr

        # 使用三个分支处理
        out1 = self.branch1(x)  # (4, 16, 512, 512)
        out2 = self.branch2(x)  # (4, 32, 256, 256)
        out3 = self.branch3(x)  # (4, 64, 128, 128)

        return out1, out2, out3


class ResnetBlock(torch.nn.Module):
    def __init__(self, num_filter, kernel_size=3, stride=1, padding=1, bias=True, activation='prelu', norm='batch'):
        super(ResnetBlock, self).__init__()
        self.conv1 = torch.nn.Conv2d(num_filter, num_filter, kernel_size, stride, padding, bias=bias)
        self.conv2 = torch.nn.Conv2d(num_filter, num_filter, kernel_size, stride, padding, bias=bias)

        self.norm = norm
        if self.norm == 'batch':
            self.bn = torch.nn.BatchNorm2d(num_filter)
        elif norm == 'instance':
            self.bn = torch.nn.InstanceNorm2d(num_filter)

        self.activation = activation
        if self.activation == 'relu':
            self.act = torch.nn.ReLU(True)
        elif self.activation == 'prelu':
            self.act = torch.nn.PReLU()
        elif self.activation == 'lrelu':
            self.act = torch.nn.LeakyReLU(0.2, True)
        elif self.activation == 'tanh':
            self.act = torch.nn.Tanh()
        elif self.activation == 'sigmoid':
            self.act = torch.nn.Sigmoid()


    def forward(self, x):
        residual = x
        if self.norm is not None:
            out = self.bn(self.conv1(x))
        else:
            out = self.conv1(x)

        if self.activation is not None:
            out = self.act(out)

        if self.norm is not None:
            out = self.bn(self.conv2(out))
        else:
            out = self.conv2(out)

        out = torch.add(out, residual)
        
        if self.activation is not None:
            out = self.act(out)
            
        return out
    
if __name__ == '__main__':
    nframes = 5
    apha = 0.5
    belta = 0.5
    nres_b = 1
    model = TDM_S(nframes, apha, belta, nres_b)

    # 创建符合输入需求的特征张量列表
    feats = [
        torch.randn(4, 16, 512, 512),
        torch.randn(4, 32, 256, 256),
        torch.randn(4, 64, 128, 128),
        torch.randn(4, 128, 64, 64),
        torch.randn(4, 256, 32, 32)
    ]

    # 运行模型
    out = model(feats)

    # 输出结果
    for i, out_feature in enumerate(out):
        print(f"Output resolution level {i + 1}: Shape {out_feature.shape}")