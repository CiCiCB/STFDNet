from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import math
import logging
import numpy as np
from os.path import join

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo


from lib.models.DCNv2.dcn_v2 import DCN

import matplotlib.pyplot as plt

from lib.models.DynamicFilter import DynamicFilter

BN_MOMENTUM = 0.1
logger = logging.getLogger(__name__)

def get_model_url(data='imagenet', name='dla34', hash='ba72cf86'):
    return join('http://dl.yf.io/dla/models', data, '{}-{}.pth'.format(name, hash))


def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, dilation=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3,
                               stride=stride, padding=dilation,
                               bias=False, dilation=dilation)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=dilation,
                               bias=False, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.stride = stride

    def forward(self, x, residual=None):
        if residual is None:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # out = out[:,:,0:residual.shape[2],0:residual.shape[3]]

        out += residual

        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, dilation=1):
        super(Bottleneck, self).__init__()
        expansion = Bottleneck.expansion
        bottle_planes = planes // expansion
        self.conv1 = nn.Conv2d(inplanes, bottle_planes,
                               kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(bottle_planes, bottle_planes, kernel_size=3,
                               stride=stride, padding=dilation,
                               bias=False, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(bottle_planes, planes,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

    def forward(self, x, residual=None):
        if residual is None:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = self.relu(out)

        return out


class BottleneckX(nn.Module):
    expansion = 2
    cardinality = 32

    def __init__(self, inplanes, planes, stride=1, dilation=1):
        super(BottleneckX, self).__init__()
        cardinality = BottleneckX.cardinality
        # dim = int(math.floor(planes * (BottleneckV5.expansion / 64.0)))
        # bottle_planes = dim * cardinality
        bottle_planes = planes * cardinality // 32
        self.conv1 = nn.Conv2d(inplanes, bottle_planes,
                               kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(bottle_planes, bottle_planes, kernel_size=3,
                               stride=stride, padding=dilation, bias=False,
                               dilation=dilation, groups=cardinality)
        self.bn2 = nn.BatchNorm2d(bottle_planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(bottle_planes, planes,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

    def forward(self, x, residual=None):
        if residual is None:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = self.relu(out)

        return out


class Root(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, residual):
        super(Root, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, 1,
            stride=1, bias=False, padding=(kernel_size - 1) // 2)
        self.bn = nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.residual = residual

    def forward(self, *x):
        children = x
        x = self.conv(torch.cat(x, 1))
        x = self.bn(x)
        if self.residual:
            x += children[0]
        x = self.relu(x)

        return x


class Tree(nn.Module):
    def __init__(self, levels, block, in_channels, out_channels, stride=1,
                 level_root=False, root_dim=0, root_kernel_size=1,
                 dilation=1, root_residual=False):
        super(Tree, self).__init__()
        if root_dim == 0:
            root_dim = 2 * out_channels
        if level_root:
            root_dim += in_channels
        if levels == 1:
            self.tree1 = block(in_channels, out_channels, stride,
                               dilation=dilation)
            self.tree2 = block(out_channels, out_channels, 1,
                               dilation=dilation)
        else:
            self.tree1 = Tree(levels - 1, block, in_channels, out_channels,
                              stride, root_dim=0,
                              root_kernel_size=root_kernel_size,
                              dilation=dilation, root_residual=root_residual)
            self.tree2 = Tree(levels - 1, block, out_channels, out_channels,
                              root_dim=root_dim + out_channels,
                              root_kernel_size=root_kernel_size,
                              dilation=dilation, root_residual=root_residual)
        if levels == 1:
            self.root = Root(root_dim, out_channels, root_kernel_size,
                             root_residual)
        self.level_root = level_root
        self.root_dim = root_dim
        self.downsample = None
        self.project = None
        self.levels = levels
        if stride > 1:
            self.downsample = nn.MaxPool2d(stride, stride=stride)
        if in_channels != out_channels:
            self.project = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM)
            )

    def forward(self, x, residual=None, children=None):
        children = [] if children is None else children
        bottom = self.downsample(x) if self.downsample else x
        residual = self.project(bottom) if self.project else bottom
        if self.level_root:
            children.append(bottom)
        x1 = self.tree1(x, residual)
        if self.levels == 1:
            x2 = self.tree2(x1)
            x = self.root(x2, x1, *children)
        else:
            children.append(x1)
            x = self.tree2(x1, children=children)
        return x


class DLA(nn.Module):
    def __init__(self, levels, channels, num_classes=1000,
                 block=BasicBlock, residual_root=False, linear_root=False):
        super(DLA, self).__init__()
        self.channels = channels
        self.num_classes = num_classes
        self.base_layer = nn.Sequential(
            nn.Conv2d(3, channels[0], kernel_size=7, stride=1,
                      padding=3, bias=False),
            nn.BatchNorm2d(channels[0], momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True))
        self.level0 = self._make_conv_level(
            channels[0], channels[0], levels[0])
        self.level1 = self._make_conv_level(
            channels[0], channels[1], levels[1], stride=2)
        self.level2 = Tree(levels[2], block, channels[1], channels[2], 2,
                           level_root=False,
                           root_residual=residual_root)
        self.level3 = Tree(levels[3], block, channels[2], channels[3], 2,
                           level_root=True, root_residual=residual_root)
        self.level4 = Tree(levels[4], block, channels[3], channels[4], 2,
                           level_root=True, root_residual=residual_root)
        self.level5 = Tree(levels[5], block, channels[4], channels[5], 2,
                           level_root=True, root_residual=residual_root)

    def _make_level(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes:
            downsample = nn.Sequential(
                nn.MaxPool2d(stride, stride=stride),
                nn.Conv2d(inplanes, planes,
                          kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes, momentum=BN_MOMENTUM),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample=downsample))
        for i in range(1, blocks):
            layers.append(block(inplanes, planes))

        return nn.Sequential(*layers)

    def _make_conv_level(self, inplanes, planes, convs, stride=1, dilation=1):
        modules = []
        for i in range(convs):
            modules.extend([
                nn.Conv2d(inplanes, planes, kernel_size=3,
                          stride=stride if i == 0 else 1,
                          padding=dilation, bias=False, dilation=dilation),
                nn.BatchNorm2d(planes, momentum=BN_MOMENTUM),
                nn.ReLU(inplace=True)])
            inplanes = planes
        return nn.Sequential(*modules)

    def forward(self, x):
        y = []
        x = self.base_layer(x)
        for i in range(5):
            x = getattr(self, 'level{}'.format(i))(x)
            y.append(x)
        return y

    def load_pretrained_model(self, data='imagenet', name='dla34', hash='ba72cf86'):
        # fc = self.fc
        if name.endswith('.pth'):
            model_weights = torch.load(data + name)
        else:
            model_url = get_model_url(data, name, hash)
            model_weights = model_zoo.load_url(model_url)
        num_classes = len(model_weights[list(model_weights.keys())[-1]])
        self.fc = nn.Conv2d(
            self.channels[-1], num_classes,
            kernel_size=1, stride=1, padding=0, bias=True)
        self.load_state_dict(model_weights)
        # self.fc = fc


def dla34(pretrained=True, **kwargs):  # DLA-34
    model = DLA([1, 1, 1, 2, 2, 1],
                [16, 32, 64, 128, 256, 512],
                block=BasicBlock, **kwargs)
    if pretrained:
        model.load_pretrained_model(data='imagenet', name='dla34', hash='ba72cf86')
    return model

class Identity(nn.Module):

    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


def fill_fc_weights(layers):
    for m in layers.modules():
        if isinstance(m, nn.Conv2d):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


def fill_up_weights(up):
    w = up.weight.data
    f = math.ceil(w.size(2) / 2)
    c = (2 * f - 1 - f % 2) / (2. * f)
    for i in range(w.size(2)):
        for j in range(w.size(3)):
            w[0, 0, i, j] = \
                (1 - math.fabs(i / f - c)) * (1 - math.fabs(j / f - c))
    for c in range(1, w.size(0)):
        w[c, 0, :, :] = w[0, 0, :, :]


class DeformConv(nn.Module):
    def __init__(self, chi, cho):
        super(DeformConv, self).__init__()
        self.actf = nn.Sequential(
            nn.BatchNorm2d(cho, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True)
        )
        self.conv = DCN(chi, cho, kernel_size=(3,3), stride=1, padding=1, dilation=1, deformable_groups=1)
        # self.conv = nn.Conv2d(chi, cho, kernel_size=(3, 3), stride=1, padding=1, dilation=1)


    def forward(self, x):
        x = self.conv(x)
        x = self.actf(x)
        return x


class IDAUp(nn.Module):

    def __init__(self, o, channels, up_f):
        super(IDAUp, self).__init__()
        for i in range(1, len(channels)):
            # print(len(channels))
            c = channels[i]
            f = int(up_f[i])  
            proj = DeformConv(c, o)
            node = DeformConv(o, o)
     
            up = nn.ConvTranspose2d(o, o, f * 2, stride=f, 
                                    padding=f // 2, output_padding=0,
                                    groups=o, bias=False)
            fill_up_weights(up)

            setattr(self, 'proj_' + str(i), proj)
            setattr(self, 'up_' + str(i), up)
            setattr(self, 'node_' + str(i), node)
                 
        
    def forward(self, layers, startp, endp):
        for i in range(startp + 1, endp):
            upsample = getattr(self, 'up_' + str(i - startp))
            project = getattr(self, 'proj_' + str(i - startp))
            layers[i] = upsample(project(layers[i]))
            #layers[i] = project(layers[i])
            node = getattr(self, 'node_' + str(i - startp))
            layers[i] = node(layers[i] + layers[i - 1])

class DLAUp(nn.Module):
    def __init__(self, startp, channels, scales, in_channels=None):
        super(DLAUp, self).__init__()
        self.startp = startp
        if in_channels is None:
            in_channels = channels
        self.channels = channels
        channels = list(channels)
        scales = np.array(scales, dtype=int)
        for i in range(len(channels) - 1):
            j = -i - 2
            setattr(self, 'ida_{}'.format(i),
                    IDAUp(channels[j], in_channels[j:],
                          scales[j:] // scales[j]))
            scales[j + 1:] = scales[j]
            in_channels[j + 1:] = [channels[j] for _ in channels[j + 1:]]

    def forward(self, layers):
        out = [layers[-1]] # start with 32
        for i in range(len(layers) - self.startp - 1):
            ida = getattr(self, 'ida_{}'.format(i))
            ida(layers, len(layers) -i - 2, len(layers))
            out.insert(0, layers[-1])
        return out


class Interpolate(nn.Module):
    def __init__(self, scale, mode):
        super(Interpolate, self).__init__()
        self.scale = scale
        self.mode = mode
        
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale, mode=self.mode, align_corners=False)
        return x

class ResASPPB(nn.Module):
    def __init__(self, channels):
        super(ResASPPB, self).__init__()
        self.conv_3_1 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, 1, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_5_1 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 4, 4, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_7_1 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 8, 8, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_3_2 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, 1, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_5_2 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 4, 4, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_7_2 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 8, 8, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_3_3 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, 1, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_5_3 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 4, 4, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.conv_7_3 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 8, 8, bias=False), nn.LeakyReLU(0.1, inplace=True))
        self.b_1 = nn.Conv2d(channels * 3, channels, 1, 1, 0, bias=False)
        self.b_2 = nn.Conv2d(channels * 3, channels, 1, 1, 0, bias=False)
        self.b_3 = nn.Conv2d(channels * 3, channels, 1, 1, 0, bias=False)
    def forward(self, x):
        buffer_1 = self.conv_3_1(x)
        buffer_1 = torch.cat((buffer_1, self.conv_5_1(x)), 1)
        buffer_1 = torch.cat((buffer_1, self.conv_7_1(x)), 1)
        buffer_1_ = self.b_1(buffer_1)

        buffer_2 = self.conv_3_2(buffer_1_)
        buffer_2 = torch.cat((buffer_2, self.conv_5_2(buffer_1_)), 1)
        buffer_2 = torch.cat((buffer_2, self.conv_7_2(buffer_1_)), 1)
        buffer_2_ = self.b_2(buffer_2)

        buffer_3 = self.conv_3_3(buffer_2_)
        buffer_3 = torch.cat((buffer_3, self.conv_5_3(buffer_2_)), 1)
        buffer_3 = torch.cat((buffer_3, self.conv_7_3(buffer_2_)), 1)
        buffer_3_ = self.b_3(buffer_3)
        return x + buffer_1_ + buffer_2_ + buffer_3_

class BasicConv3d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0):
        super(BasicConv3d, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=False) # verify bias false
        self.bn = nn.BatchNorm3d(out_channels,
                                 eps=0.001, # value found in tensorflow
                                 momentum=0.1, # default pytorch value
                                 affine=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class baseNet3D(nn.Module):

    def __init__(self, channel_input, channels):
        super(baseNet3D, self).__init__()
        self.branch1 = nn.Sequential(
            BasicConv3d(in_channels=channel_input, out_channels=channels[0], kernel_size=(1, 1, 5), stride=(1, 1, 1), padding=(0, 0, 2)),
            BasicConv3d(in_channels=channels[0], out_channels=channels[0], kernel_size=(1, 5, 1), stride=(1, 1, 1), padding=(0, 2, 0)),
            BasicConv3d(in_channels=channels[0], out_channels=channels[0], kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0)),
            # BasicConv3d(in_channels=64, out_channels=128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
        )

        self.branch2 = nn.Sequential(
            BasicConv3d(in_channels=channels[0], out_channels=channels[1], kernel_size=(1, 1, 3), stride=(1, 1, 1), padding=(0, 0, 1)),
            BasicConv3d(in_channels=channels[1], out_channels=channels[1], kernel_size=(1, 3, 1), stride=(1, 1, 1), padding=(0, 1, 0)),
            BasicConv3d(in_channels=channels[1], out_channels=channels[1], kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0)),
            # BasicConv3d(in_channels=64, out_channels=128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
        )
        self.branch3 = nn.Sequential(
            BasicConv3d(in_channels=channels[1], out_channels=channels[2], kernel_size=(1, 1, 3), stride=(1, 1, 1), padding=(0, 0, 1)),
            BasicConv3d(in_channels=channels[2], out_channels=channels[2], kernel_size=(1, 3, 1), stride=(1, 1, 1), padding=(0, 1, 0)),
            BasicConv3d(in_channels=channels[2], out_channels=channels[2], kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0)),
            # BasicConv3d(in_channels=64, out_channels=128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
        )

        self.maxpool = nn.MaxPool3d([1, 2, 2])
        self.maxpool1 = nn.MaxPool3d([3, 1, 1])

        scales = [2 ** i for i in range(len(channels[0:]))]
        self.dla_up = DLAUp(0, channels[0:], scales)

    def forward(self, x):
        layers = []

        # x = x.unsqueeze(1)
        x = self.branch1(x)
        layers.append(self.maxpool1(x).squeeze(2))
        x = self.maxpool(x)

        x = self.branch2(x)
        layers.append(self.maxpool1(x).squeeze(2))
        x = self.maxpool(x)

        x = self.branch3(x)
        layers.append(self.maxpool1(x).squeeze(2))

        layersnew = self.dla_up(layers)

        return layersnew



class DLASeg(nn.Module):
    def __init__(self, heads, final_kernel,
                  head_conv, out_channel=0):
        super(DLASeg, self).__init__()
        self.first_level = 0  # int(np.log2(down_ratio))
        self.last_level = 3  # last_level
        # 加入频域滤波器 _wb
        self.dynamicFilter = DynamicFilter(3, size=512)

        self.base = dla34(pretrained=True)
        # channels = [32, 64, 128, 256, 512, 1024]#self.base.channels
        channels = [16, 32, 64,128,256]  # self.base.channels
        scales = [2 ** i for i in range(len(channels[self.first_level:]))]
        self.dla_up = DLAUp(self.first_level, channels[self.first_level:], scales)
        channel_input = 3
        channels3d = [16, 32, 64]
        self.base3d = baseNet3D(channel_input, channels3d)

        channelsFuse = [16, 16, 32, 64]

        self.first_level = 1  # int(np.log2(down_ratio))
        self.last_level = 4  # last_level

        if out_channel == 0:
            out_channel = channelsFuse[self.first_level]

        self.ida_up = IDAUp(out_channel, channelsFuse[self.first_level:self.last_level],
                            [2 ** i for i in range(self.last_level - self.first_level)])
        # 定义多个降维卷积层
        self.spatial_reduction_16 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.spatial_reduction_32 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1)
        self.spatial_reduction_64 = nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1)

        # GRU for temporal modeling
        self.temporal_model = nn.GRU(input_size=32, hidden_size=128, num_layers=1,
                                     batch_first=True)
        # 线性层在 forward 中根据 input 大小定义
        self.linear_projection = None # 这里的输入大小需要根据实际情况调整

        self.heads = heads
        for head in self.heads:
            classes = self.heads[head]
            if head_conv > 0:
                fc = nn.Sequential(
                    nn.Conv2d(channelsFuse[self.first_level], head_conv,
                              kernel_size=3, padding=1, bias=True),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(head_conv, classes,
                              kernel_size=final_kernel, stride=1,
                              padding=final_kernel // 2, bias=True))
                if 'hm' in head:
                    fc[-1].bias.data.fill_(-2.19)
                else:
                    fill_fc_weights(fc)
            else:
                fc = nn.Conv2d(channelsFuse[self.first_level], classes,
                               kernel_size=final_kernel, stride=1,
                               padding=final_kernel // 2, bias=True)
                if 'hm' in head:
                    fc.bias.data.fill_(-2.19)
                else:
                    fill_fc_weights(fc)
            self.__setattr__(head, fc)

    def forward(self, x):
        device = x.device  # 确保我们使用输入的设备
        xx = x[:, :, 0, :, :]
        batch_size, C, N, H, W = x.size()  # Assuming x shape is (B, C, N, H, W)

        # Get outputs from base3d
        layerstemporal = self.base3d(x)  # This should return a list of tensors
        temporal_outputs = []

        # Process each output from base3d
        for output in layerstemporal:
            if output.dim() == 4:
                if output.size(1) == 16:
                    reduced_output = self.spatial_reduction_16(output)
                elif output.size(1) == 32:
                    reduced_output = self.spatial_reduction_32(output)
                elif output.size(1) == 64:
                    reduced_output = self.spatial_reduction_64(output)
                else:
                    raise ValueError("Unexpected channel size in base3d output")

                output_flat = reduced_output.view(batch_size, -1).to(device)

                if self.linear_projection is None or self.linear_projection.in_features != output_flat.size(-1):
                    self.linear_projection = nn.Linear(output_flat.size(-1), 32).to(device)

                output_flat = self.linear_projection(output_flat)
                reshaped_output = output_flat.unsqueeze(1).expand(-1, N, -1)

                gru_output, _ = self.temporal_model(reshaped_output)
                temporal_outputs.append(gru_output)

        layersspatial = self.base(xx.to(device))
        layersspatial2 = self.dynamicFilter(xx.to(device))
        layers1 = self.dla_up(layersspatial)

        layers = []

        for ii in range(3):
            temporal_output = temporal_outputs[ii]  # GRU 输出形状为 (batch_size, N, hidden_size)

            # 将 temporal_output 转换为 5D 张量 (batch_size, N, hidden_size, 1, 1)
            temporal_output = temporal_output.unsqueeze(3).unsqueeze(4)  # (batch_size, N, hidden_size, 1, 1)

            # 使用 reshape 替代 view，确保内存布局连续
            temporal_output = temporal_output.reshape(-1, temporal_output.shape[2], 1,
                                                      1)  # (batch_size * N, hidden_size, 1, 1)

            # 确保卷积层的权重在正确的设备上
            device = temporal_output.device  # 获取 temporal_output 张量所在的设备

            # 为 temporal_output 添加卷积层调整通道数
            if ii == 0:
                conv_adjust = nn.Conv2d(in_channels=temporal_output.shape[1], out_channels=16,
                                        kernel_size=1, stride=1, padding=0).to(device)
            elif ii == 1:
                conv_adjust = nn.Conv2d(in_channels=temporal_output.shape[1], out_channels=32,
                                        kernel_size=1, stride=1, padding=0).to(device)
            else:
                conv_adjust = nn.Conv2d(in_channels=temporal_output.shape[1], out_channels=64,
                                        kernel_size=1, stride=1, padding=0).to(device)

            # 对 temporal_output 进行卷积操作，调整通道数
            temporal_output = conv_adjust(temporal_output)

            # 将 temporal_output 调整为与 layers1[ii] 相同的空间分辨率
            temporal_output = F.interpolate(temporal_output, size=(layers1[ii].shape[2], layers1[ii].shape[3]),
                                            mode='bilinear', align_corners=False)

            # 如果需要恢复到 (batch_size, N, hidden_size, H, W)
            temporal_output = temporal_output.reshape(batch_size, N, -1, temporal_output.shape[2],
                                                      temporal_output.shape[3])

            # # 打印调试信息
            # print(f"layers1[ii] shape: {layers1[ii].shape}")
            # print(f"layersspatial2[ii] shape: {layersspatial2[ii].shape}")
            # print(f"temporal_output shape before adjustment: {temporal_output.shape}")

            # 确保 temporal_output 的通道数与 layers1[ii] 一致
            if layers1[ii].shape[1] != temporal_output.shape[2]:
                # print(f"Adjusting temporal_output channels from {temporal_output.shape[1]} to {layers1[ii].shape[1]}")
                # 使用 1x1 卷积调整通道数
                conv_adjust = nn.Conv2d(in_channels=temporal_output.shape[2], out_channels=layers1[ii].shape[1],
                                        kernel_size=1, stride=1, padding=0).to(temporal_output.device)
                temporal_output = conv_adjust(temporal_output)
                # print(f"temporal_output shape after channel adjustment: {temporal_output.shape}")

            # 调整时间步数 (N) 的维度
            temporal_output = temporal_output.mean(dim=1)  # 对时间步 (N) 进行平均，得到每个位置的时间步的平均特征
            # print(f"temporal_output shape after averaging time steps: {temporal_output.shape}")

            # 检查空间分辨率是否匹配
            if layers1[ii].shape[2:] != temporal_output.shape[2:]:
                # print(
                #     f"Adjusting temporal_output resolution from {temporal_output.shape[2:]} to {layers1[ii].shape[2:]}")
                # 调整空间分辨率
                temporal_output = F.interpolate(temporal_output, size=(layers1[ii].shape[2], layers1[ii].shape[3]),
                                                mode='bilinear', align_corners=False)
                # print(f"temporal_output shape after resolution adjustment: {temporal_output.shape}")

            # 进行特征融合
            layers.append(layers1[ii] + layersspatial2[ii] + temporal_output)

        y = []
        for i in range(self.last_level - self.first_level):
            y.append(layers[i].clone())
        self.ida_up(y, 0, len(y))

        z = {}
        for head in self.heads:
            z[head] = self.__getattr__(head)(y[-1])
        return [z]

    # a = layers1[ii]
    # aa = a.sum(1).squeeze().cpu().numpy()
    # plt.figure()
    # plt.imshow(aa)
    # a = layerstemporal[ii]
    # aa = a.sum(1).squeeze().cpu().numpy()
    # plt.figure()

def DSFNet_Fre_GRU(heads, head_conv=128):
    model = DLASeg(heads,final_kernel=1,
                 head_conv=head_conv)
    return model


def load_model(model, model_path, optimizer=None, resume=False,
               lr=None, lr_step=None):
    # start_epoch = 0
    checkpoint = torch.load(model_path, map_location=lambda storage, loc: storage)
    print('loaded {}, epoch {}'.format(model_path, checkpoint['epoch']))
    state_dict_ = checkpoint['state_dict']
    state_dict = {}

    # convert data_parallal to model
    for k in state_dict_:
        if k.startswith('module') and not k.startswith('module_list'):
            state_dict[k[7:]] = state_dict_[k]
        else:
            state_dict[k] = state_dict_[k]
    model_state_dict = model.state_dict()

    # check loaded parameters and created model parameters
    msg = 'If you see this, your model does not fully load the ' + \
          'pre-trained weight. Please make sure ' + \
          'you have correctly specified --arch xxx ' + \
          'or set the correct --num_classes for your own dataset.'
    for k in state_dict:
        if k in model_state_dict:
            if state_dict[k].shape != model_state_dict[k].shape:
                print('Skip loading parameter {}, required shape{}, ' \
                      'loaded shape{}. {}'.format(
                    k, model_state_dict[k].shape, state_dict[k].shape, msg))
                state_dict[k] = model_state_dict[k]
        else:
            print('Drop parameter {}.'.format(k) + msg)
    for k in model_state_dict:
        if not (k in state_dict):
            print('No param {}.'.format(k) + msg)
            state_dict[k] = model_state_dict[k]
    model.load_state_dict(state_dict, strict=False)

    # resume optimizer parameters
    if optimizer is not None and resume:
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch']
            start_lr = lr
            for step in lr_step:
                if start_epoch >= step:
                    start_lr *= 0.1
            for param_group in optimizer.param_groups:
                param_group['lr'] = start_lr
            print('Resumed optimizer with start lr', start_lr)
        else:
            print('No optimizer parameters in checkpoint.')
    if optimizer is not None:
        return model, optimizer, start_epoch
    else:
        return model


def save_model(path, epoch, model, optimizer=None):
    if isinstance(model, torch.nn.DataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    data = {'epoch': epoch,
            'state_dict': state_dict}
    if not (optimizer is None):
        data['optimizer'] = optimizer.state_dict()
    torch.save(data, path)

# if __name__ == '__main__':
    # net = get_pose_net({'hm': 1, 'wh': 2, 'reg': 2}, 256).cuda()
    # from thop import profile
    # input  = torch.random(1,1,5,256,256).cuda()
    # flops,params = profile(net, inputs=(input,))
    # print('Number of parameters: %.2fM'%(params/1e6))
    # print('Number of FLOPs: %.2fG'%(flops/1e9))

if __name__ == '__main__':
    net = get_pose_net({'hm': 1, 'wh': 2, 'reg': 2}, 256)
    total = sum([param.nelement() for param in net.parameters()])
    print('   Number of params: %.2fM' % (total / 1e6))


