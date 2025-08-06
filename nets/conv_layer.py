import torch
import torch.nn as nn

import torch
import torch.nn as nn


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1):
        super(ConvLayer, self).__init__()
        # 主卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)
        # 批量归一化层
        self.bn1 = nn.BatchNorm2d(out_channels)
        # ReLU 激活函数
        self.relu1 = nn.ReLU()

        # 用于残差连接的卷积层，如果输入和输出通道数不一致，需要进行通道调整
        if in_channels!= out_channels or stride!= 1:
            self.shortcut_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
            self.shortcut_bn = nn.BatchNorm2d(out_channels)
        else:
            self.shortcut_conv = None
            self.shortcut_bn = None

    def forward(self, x):
        residual = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        if self.shortcut_conv is not None:
            residual = self.shortcut_conv(residual)
            residual = self.shortcut_bn(residual)

        x = x + residual

        return x