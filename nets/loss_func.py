import torch
import torch.nn as nn
from torchvision.models import vgg19  # 导入 VGG19 模型
from torchvision.transforms.functional import to_pil_image
from torchvision.transforms import ToTensor
from torchmetrics.image import StructuralSimilarityIndexMeasure
import cv2
import numpy as np

# 定义 RGB 到 CIELAB 的转换函数
def rgb_to_lab(image):
    """
    将 RGB 图像转换为 CIELAB 图像
    :param image: 输入的 RGB 图像，形状为 (batch_size, 3, height, width)
    :return: CIELAB 图像，形状为 (batch_size, 3, height, width)
    """
    # 保存原始设备信息
    device = image.device
    batch_size, _, height, width = image.shape
    image = image.permute(0, 2, 3, 1).detach().cpu().numpy()  # 转换为 (batch_size, height, width, 3)
    lab_images = []
    for i in range(batch_size):
        rgb_image = (image[i] * 255).astype(np.uint8)
        lab_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
        lab_images.append(lab_image)
    lab_images = np.stack(lab_images, axis=0)
    lab_images = torch.from_numpy(lab_images).permute(0, 3, 1, 2).float() / 255.0
    # 将结果张量移动到原始设备上
    return lab_images.to(device)

# 定义 CIELAB 空间损失
class CIELABLoss(nn.Module):
    def __init__(self):
        super(CIELABLoss, self).__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        pred_lab = rgb_to_lab(pred)
        target_lab = rgb_to_lab(target)
        return self.mse(pred_lab, target_lab)

# 定义感知损失
class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super(PerceptualLoss, self).__init__()
        self.vgg = vgg19(pretrained=True).features[:16]  # 使用 VGG19 模型
        for param in self.vgg.parameters():
            param.requires_grad = False
        # 将 VGG 模型移动到指定设备
        self.vgg = self.vgg.to(device)
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        return self.mse(pred_features, target_features)

# 定义组合损失函数
class CombinedLoss(nn.Module):
    def __init__(self, device, alpha=0.2, beta=0.3, gamma=0.5, delta=0.2):
        super(CombinedLoss, self).__init__()
        self.cielab_loss = CIELABLoss()
        self.mse_loss = nn.MSELoss()
        self.perceptual_loss = PerceptualLoss(device)
        self.ssim_loss = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def forward(self, pred, target):
        cielab_loss = self.cielab_loss(pred, target)
        mse_loss = self.mse_loss(pred, target)
        perceptual_loss = self.perceptual_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        # SSIM 值越大表示越相似，所以用 1 - ssim 作为损失
        ssim_loss = 1 - ssim
        return self.alpha * cielab_loss + self.beta * mse_loss + self.gamma * perceptual_loss + self.delta * ssim_loss