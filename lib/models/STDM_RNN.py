class TDM_S(nn.Module):
    def __init__(self, nframes, alpha=0.5, beta=0.5, nres_b=1):
        super(TDM_S, self).__init__()

        self.nframes = nframes
        self.alpha = alpha
        self.beta = beta
        base_filter = 128

        self.feat_diff = ConvBlock(128, 64, 3, 1, 1, activation='prelu', norm=None)

        self.conv1 = ConvBlock((self.nframes-1)*64, base_filter, 3, 1, 1, activation='prelu', norm=None)

        self.res_feat1 = self.create_resnet_block(base_filter, 128, nres_b)
        self.res_feat2 = self.create_resnet_block(base_filter, 128, nres_b)

        # Adding an RNN to capture temporal dynamics
        self.rnn = nn.GRU(input_size=64, hidden_size=128, num_layers=2, batch_first=True)

        self.avg_diff = nn.AvgPool2d(kernel_size=2, stride=2)

    def create_resnet_block(self, in_channels, out_channels, n_blocks, kernel_size=3):
        return nn.Sequential(
            *[ResnetBlock(in_channels, kernel_size=kernel_size, stride=1, padding=1, bias=True, activation='prelu', norm=None) for _ in range(n_blocks)],
            ConvBlock(in_channels, out_channels, kernel_size, 1, 1, activation='prelu', norm=None)
        )

    def upsample_features(self, x, scale_factor=2):
        return F.interpolate(x, scale_factor=scale_factor, mode='bilinear', align_corners=True)

    def forward(self, feats):
        frame_list = feats

        rgb_diff = [frame_list[i] - frame_list[i+1] for i in range(self.nframes-1)]
        rgb_diff = torch.stack(rgb_diff, dim=1)

        B, N, C, H, W = rgb_diff.size()

        lr_f0 = feats[-1]
        diff_f = self.feat_diff(rgb_diff.view(-1, C, H, W))

        down_diff_f = self.avg_diff(diff_f).view(B, N, -1, H//2, W//2)
        stack_diff = torch.cat([down_diff_f[:, j, :, :, :] for j in range(N)], dim=1)

        stack_diff = self.conv1(stack_diff)

        # Temporal feature modeling with RNN
        rnn_out, _ = self.rnn(stack_diff.view(B, N, -1))  # Flatten to (B, N, C) for RNN input
        rnn_out = rnn_out[:, -1, :].view(B, 128, H, W)  # Use the last time step

        up_diff1 = self.upsample_features(self.res_feat1(stack_diff))
        up_diff2 = self.upsample_features(stack_diff)

        compen_lr = self.alpha * lr_f0 + self.beta * up_diff2
        compen_lr = self.res_feat2(compen_lr)
        compen_lr = self.alpha * compen_lr + self.beta * up_diff1

        # Combine RNN output with compensated features
        compen_lr += rnn_out

        return compen_lr
