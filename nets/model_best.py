import torch
import torch.nn as nn
# 假设 DCNv4 和 SwinTransformer 模块已经正确实现并可以导入
from DCNv4.modules.dcnv4 import DCNv4
from .swinT import SwinTransformer


class Conv_half(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        """
        初始化模型。
        :param in_channels: 输入图像的通道数，默认为 3（RGB 图像）
        :param out_channels: 卷积层的输出通道数，默认为 64
        """
        super(Conv_half, self).__init__()
        # 定义卷积层，使用 3x3 的卷积核，padding 为 1 以保持卷积过程中图像的空间尺寸不变
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        # 定义批量归一化层
        self.bn = nn.BatchNorm2d(out_channels)
        # 定义激活函数，这里使用 ReLU
        self.relu = nn.ReLU(inplace=True)
        # 定义最大池化层，使用 2x2 的池化核，步长为 2，用于将图像尺寸缩小一半
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 处理输入通道数和输出通道数不一致的情况
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        """
        前向传播函数。
        :param x: 输入的图像张量，形状为 (batch_size, in_channels, height, width)
        :return: 输出的特征图张量，形状为 (batch_size, out_channels, height//2, width//2)
        """
        # 图像先经过卷积层进行特征提取
        out = self.conv(x)
        # 经过批量归一化层
        out = self.bn(out)
        # 加上残差连接
        out += self.shortcut(x)
        # 经过激活函数
        out = self.relu(out)
        # 再经过池化层进行下采样，使图像尺寸减半
        out = self.pool(out)
        return out


class DCNv4_half(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        """
        初始化模型。
        :param in_channels: 输入图像的通道数，默认为 3（RGB 图像）
        :param out_channels: 卷积层的输出通道数，默认为 64
        """
        super(DCNv4_half, self).__init__()
        # 定义卷积层，使用 3x3 的卷积核，padding 为 1 以保持卷积过程中图像的空间尺寸不变
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        # 定义批量归一化层
        self.bn1 = nn.BatchNorm2d(out_channels)
        # 定义激活函数，这里使用 ReLU
        self.relu1 = nn.ReLU(inplace=True)

        self.dcnv4 = DCNv4(channels=out_channels, kernel_size=3, stride=1, pad=1, group=4)
        # 定义批量归一化层
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 定义激活函数，这里使用 ReLU
        self.relu2 = nn.ReLU(inplace=True)
        # 定义最大池化层，使用 2x2 的池化核，步长为 2，用于将图像尺寸缩小一半
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)


        self.shortcut = nn.Identity()

    def forward(self, x):
        """
        前向传播函数。
        :param x: 输入的图像张量，形状为 (batch_size, in_channels, height, width)
        :return: 输出的特征图张量，形状为 (batch_size, out_channels, height//2, width//2)
        """
        out = self.conv(x)
        # 经过批量归一化层
        out = self.bn1(out)
        # 经过激活函数
        out = self.relu1(out)
        # 调整通道数以匹配 DCNv4 的输入要求
        identity = out
        out = out.permute(0, 2, 3, 1)
        N, H, W, C = out.shape
        out = out.reshape(N, H * W, C)
        out = self.dcnv4(out)
        out = out.reshape(N, H, W, C)
        out = out.permute(0, 3, 1, 2)
        # 经过批量归一化层
        out = self.bn2(out)
        # 加上残差连接
        out += self.shortcut(identity)
        # 经过激活函数
        out = self.relu2(out)
        out = self.pool(out)
        return out


class NOeSIS(nn.Module):
    def __init__(self):
        super(NOeSIS, self).__init__()
        # DCNV4 层
        self.dcnv4_1 = DCNv4_half(in_channels=3, out_channels=64)  # 128x128
        self.dcnv4_2 = DCNv4_half(in_channels=64, out_channels=128)  # 64x64
        self.dcnv4_3 = DCNv4_half(in_channels=128, out_channels=256)  # 32x32
        self.dcnv4_4 = DCNv4_half(in_channels=256, out_channels=512)  # 16x16
        self.dcnv4_5 = DCNv4_half(in_channels=512, out_channels=1024)  # 8x8

        # Swin Transformer 模型
        self.swin_transformer = SwinTransformer(img_size=256, patch_size=4, in_chans=3, num_classes=1000,
                                                embed_dim=128, depths=[2, 2, 6, 2], num_heads=[4, 8, 16, 32],
                                                window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                                                drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                                                norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                                                use_checkpoint=False)

        # 卷积层
        self.conv_1 = Conv_half(in_channels=6, out_channels=64)
        self.conv_2 = Conv_half(in_channels=64, out_channels=128)
        self.conv_3 = Conv_half(in_channels=128, out_channels=256)
        self.conv_4 = Conv_half(in_channels=256, out_channels=512)
        self.conv_5 = Conv_half(in_channels=512, out_channels=1024)

        # 双线性插值加卷积层替换反卷积层
        self.upsample1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = nn.Conv2d(1024 * 3, 512, kernel_size=3, padding=1)
        self.bn_up1 = nn.BatchNorm2d(512)
        self.relu_up1 = nn.ReLU(inplace=True)

        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = nn.Conv2d(512 * 3 + 256, 256, kernel_size=3, padding=1)
        self.bn_up2 = nn.BatchNorm2d(256)
        self.relu_up2 = nn.ReLU(inplace=True)

        self.upsample3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up3 = nn.Conv2d(256 * 3 + 128, 128, kernel_size=3, padding=1)
        self.bn_up3 = nn.BatchNorm2d(128)
        self.relu_up3 = nn.ReLU(inplace=True)

        self.upsample4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up4 = nn.Conv2d(128 * 3 + 64, 64, kernel_size=3, padding=1)
        self.bn_up4 = nn.BatchNorm2d(64)
        self.relu_up4 = nn.ReLU(inplace=True)

        self.upsample5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up5 = nn.Conv2d(64 * 3, 3, kernel_size=3, padding=1)
        # 最后一层可以使用 Sigmoid 激活函数将输出限制在 [0, 1] 范围内
        self.sigmoid = nn.Sigmoid()

    def forward(self, input1, input2, input3):
        # original输入处理，DCNv4和Swin Transformer
        x = self.dcnv4_1(input1)
        x1 = self.dcnv4_2(x)
        x2 = self.dcnv4_3(x1)
        x3 = self.dcnv4_4(x2)
        x4 = self.dcnv4_5(x3)

        swin_outputs = self.swin_transformer(input1)
        swin_1 = swin_outputs[-4]
        swin_1 = torch.reshape(swin_1, (swin_1.shape[0], -1, x1.shape[2], x1.shape[3]))

        swin_2 = swin_outputs[-3]
        swin_2 = torch.reshape(swin_2, (swin_2.shape[0], -1, x2.shape[2], x2.shape[3]))

        swin_3 = swin_outputs[-2]
        swin_3 = torch.reshape(swin_3, (swin_3.shape[0], -1, x3.shape[2], x3.shape[3]))

        swin_4 = swin_outputs[-1]
        swin_4 = torch.reshape(swin_4, (swin_4.shape[0], -1, x4.shape[2], x4.shape[3]))

        # reflectance和shading输入处理，conv
        y = self.conv_1(torch.cat([input2, input3], dim=1))
        y1 = self.conv_2(y)
        y2 = self.conv_3(y1)
        y3 = self.conv_4(y2)
        y4 = self.conv_5(y3)

        # 上采样过程
        z3 = self.upsample1(torch.cat([x4, y4, swin_4], dim=1))
        z3 = self.conv_up1(z3)
        z3 = self.bn_up1(z3)
        z3 = self.relu_up1(z3)

        z2 = self.upsample2(torch.cat([x3, y3, z3, swin_3], dim=1))
        z2 = self.conv_up2(z2)
        z2 = self.bn_up2(z2)
        z2 = self.relu_up2(z2)

        z1 = self.upsample3(torch.cat([x2, y2, z2, swin_2], dim=1))
        z1 = self.conv_up3(z1)
        z1 = self.bn_up3(z1)
        z1 = self.relu_up3(z1)

        z = self.upsample4(torch.cat([x1, y1, z1, swin_1], dim=1))
        z = self.conv_up4(z)
        z = self.bn_up4(z)
        z = self.relu_up4(z)

        output = self.upsample5(torch.cat([x, y, z], dim=1))
        output = self.conv_up5(output)
        # 最后一层使用 Sigmoid 激活函数
        output = self.sigmoid(output)

        return output


import torch
import torch.nn as nn


class MarkovianDiscriminator(nn.Module):
    def __init__(self, in_channels=3, hidden_size=128, num_layers=2):
        super(MarkovianDiscriminator, self).__init__()
        # 初始卷积层
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1)
        self.relu1 = nn.LeakyReLU(0.2)

        # 第二层卷积
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.LeakyReLU(0.2)

        # 将特征图展平以便输入到LSTM
        self.flatten = nn.Flatten()

        # LSTM层，用于捕捉序列中的依赖关系
        self.lstm = nn.LSTM(input_size=128, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)

        # 全连接层进行最终的判别
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 卷积层处理
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.bn2(self.conv2(x)))

        # 展平特征图
        x = self.flatten(x)

        # 调整形状以适应LSTM输入（batch_size, sequence_length, input_size）
        batch_size = x.size(0)
        x = x.view(batch_size, -1, 128)

        # LSTM处理
        lstm_out, _ = self.lstm(x)
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]

        # 全连接层和sigmoid激活
        x = self.fc(last_output)
        x = self.sigmoid(x)

        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        raise RuntimeError("DCNv4 is not implemented on the CPU. Please use a GPU.")

    # 随机生成三个输入图像张量，假设输入图像通道数为 3，大小为 256x256
    input1 = torch.randn(1, 3, 256, 256).to(device)
    input2 = torch.randn(1, 3, 256, 256).to(device)
    input3 = torch.randn(1, 3, 256, 256).to(device)

    # 创建网络实例并转移到 GPU
    model = NOeSIS().to(device)

    # 前向传播
    output = model(input1, input2, input3)
    print("Output shape:", output.shape)