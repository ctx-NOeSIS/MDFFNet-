import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from nets.tryment import *
from nets.loss_func import *
from tqdm import tqdm
import numpy as np
import random



# 设置随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 定义随机种子
seed = 3407
set_seed(seed)

class SameRandomCrop(object):
    def __init__(self, size):
        # 确保size是(height, width)元组形式
        if isinstance(size, int):
            self.size = (size, size)  # 如果是整数，转换为正方形裁剪
        else:
            self.size = size  # 假设已经是(height, width)形式
        self.crop_params = None

    def __call__(self, img):
        if self.crop_params is None:
            w, h = img.size
            th, tw = self.size  # 现在self.size保证是元组
            i = torch.randint(0, h - th + 1, size=(1,)).item()
            j = torch.randint(0, w - tw + 1, size=(1,)).item()
            self.crop_params = (i, j, th, tw)
        return transforms.functional.crop(img, *self.crop_params)




# 自定义数据集类
class CustomDataset(Dataset):
    def __init__(self, folder1, folder2, folder3, gt_folder, transform=None):
        self.folder1 = folder1
        self.folder2 = folder2
        self.folder3 = folder3
        self.gt_folder = gt_folder
        self.transform = transform
        # 获取 folder1 中所有图像文件名（去除后缀）
        self.image_names = [os.path.splitext(f)[0] for f in os.listdir(folder1) if
                            f.endswith(('.png', '.jpg', '.JPEG'))]

    def __len__(self):
        return len(self.image_names)

    # def __getitem__(self, idx):
    #     image_name = self.image_names[idx]
    #     # 读取第一个文件夹中的图像
    #     # img1_path = os.path.join(self.folder1, f'{image_name}.jpg')
    #     # img1 = Image.open(img1_path).convert('RGB')
    #     supported_exts = ['.jpg', '.JPEG', '.png', '.bmp', '.gif', '.tiff', '.webp']  # 支持格式列表
    #     for ext in supported_exts:
    #         img1_path = os.path.join(self.folder1, f"{image_name}{ext}")
    #         if os.path.exists(img1_path):
    #             try:
    #                 img1 = Image.open(img1_path).convert('RGB')  # 读取并统一转换为RGB模式
    #                 break  # 找到文件后退出循环
    #             except Exception as e:
    #                 print(f"读取失败：{img1_path}，错误：{e}")
    #                 continue
    #     # 读取第二个文件夹中加 _pred_alb 后缀的图像
    #     img2_path = os.path.join(self.folder2, f'{image_name}_pred_alb.png')
    #     img2 = Image.open(img2_path).convert('RGB')
    #     # 读取第三个文件夹中加 _pred_shd 后缀的图像
    #     img3_path = os.path.join(self.folder3, f'{image_name}_pred_shd.png')
    #     img3 = Image.open(img3_path).convert('RGB')
    #     # 读取 ground truth 文件夹中的图像
    #     # gt_img_path = os.path.join(self.gt_folder, f'{image_name}.jpg')
    #     # gt_img = Image.open(gt_img_path).convert('RGB')
    #
    #     for ext in supported_exts:
    #         gt_img_path = os.path.join(self.gt_folder, f"{image_name}{ext}")
    #         if os.path.exists(gt_img_path):
    #             try:
    #                 gt_img = Image.open(gt_img_path).convert('RGB')  # 读取并统一转换为RGB模式
    #                 break  # 找到文件后退出循环
    #             except Exception as e:
    #                 print(f"读取失败：{gt_img_path}，错误：{e}")
    #                 continue
    #
    #     if self.transform:
    #         img1 = self.transform(img1)
    #         img2 = self.transform(img2)
    #         img3 = self.transform(img3)
    #         gt_img = self.transform(gt_img)
    #
    #     return img1, img2, img3, gt_img



    def __getitem__(self, idx):
        image_name = self.image_names[idx]

        # 读取第一个文件夹中的图像（原始输入）
        for ext in ['.jpg', '.JPEG', '.png', '.bmp', '.gif', '.tiff', '.webp']:
            img1_path = os.path.join(self.folder1, f"{image_name}{ext}")
            if os.path.exists(img1_path):
                try:
                    img1 = Image.open(img1_path).convert('RGB')
                    break
                except Exception as e:
                    print(f"读取失败：{img1_path}，错误：{e}")
                    continue

        # 读取ground truth图像
        for ext in ['.jpg', '.JPEG', '.png', '.bmp', '.gif', '.tiff', '.webp']:
            gt_img_path = os.path.join(self.gt_folder, f"{image_name}{ext}")
            if os.path.exists(gt_img_path):
                try:
                    gt_img = Image.open(gt_img_path).convert('RGB')
                    break
                except Exception as e:
                    print(f"读取失败：{gt_img_path}，错误：{e}")
                    continue

        if self.transform:
            img1 = self.transform(img1)
            gt_img = self.transform(gt_img)
            # 生成全黑的反射图和阴影图（三通道）
            img2 = torch.zeros_like(img1)  # 反射图全黑
            img3 = torch.zeros_like(img1)  # 阴影图全黑

        return img1, img2, img3, gt_img




transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# transform = transforms.Compose([
#     transforms.Resize((288, 288)),
#     SameRandomCrop(256),
#     transforms.ToTensor(),
# ])


# 定义训练集文件夹路径
train_folder1 = 'C:/Users\86189\Desktop\database\EUVP/train/original'
train_folder2 = 'C:/Users\86189\Desktop\database\EUVP/train/reflectance'
train_folder3 = 'C:/Users\86189\Desktop\database\EUVP/train/shading'
train_gt_folder = 'C:/Users\86189\Desktop\database\EUVP/train/groundtruth'

# 定义验证集文件夹路径
val_folder1 = 'C:/Users\86189\Desktop\database\EUVP/val/original'
val_folder2 = 'C:/Users\86189\Desktop\database\EUVP/val/reflectance'
val_folder3 = 'C:/Users\86189\Desktop\database\EUVP/val/shading'
val_gt_folder = 'C:/Users\86189\Desktop\database\EUVP/val/groundtruth'

# 创建训练集和数据加载器
train_dataset = CustomDataset(train_folder1, train_folder2, train_folder3, train_gt_folder, transform=transform)
batch_size = 12
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# 创建验证集和数据加载器
val_dataset = CustomDataset(val_folder1, val_folder2, val_folder3, val_gt_folder, transform=transform)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 初始化生成器模型
generator = NOeSIS()

# 初始化判别器模型
discriminator = MarkovianDiscriminator()

# 定义设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator.to(device)
discriminator.to(device)

# 定义生成器的损失函数和优化器
generator_criterion = CombinedLoss(device)
generator_optimizer = optim.Adam(generator.parameters(), lr=0.0002)

# 定义判别器的优化器，注意 WGAN 一般使用 RMSprop 或 Adam 并降低学习率
discriminator_optimizer = optim.RMSprop(discriminator.parameters(), lr=0.000005)

# 创建学习率调度器
generator_scheduler = optim.lr_scheduler.StepLR(generator_optimizer, step_size=20, gamma=0.8)
discriminator_scheduler = optim.lr_scheduler.StepLR(discriminator_optimizer, step_size=20, gamma=0.8)

# 训练模型
num_epochs = 600

# 初始化最小验证损失为无穷大
min_val_loss = float('inf')

# 检查是否存在预训练的生成器模型文件
pretrained_generator_path = 'latest_generator_EUVP.pth'
start_epoch = 0
if os.path.exists(pretrained_generator_path):
    checkpoint = torch.load(pretrained_generator_path)
    generator.load_state_dict(checkpoint['model_state_dict'])
    generator_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    generator_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = checkpoint['epoch']
    print(f"Loaded pre-trained generator from {pretrained_generator_path} at epoch {start_epoch}")

# 检查是否存在预训练的判别器模型文件
pretrained_discriminator_path = 'latest_discriminator_EUVP.pth'
if os.path.exists(pretrained_discriminator_path):
    checkpoint = torch.load(pretrained_discriminator_path)
    discriminator.load_state_dict(checkpoint['model_state_dict'])
    discriminator_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    discriminator_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    print(f"Loaded pre-trained discriminator from {pretrained_discriminator_path}")

# WGAN 中判别器更新次数
critic_iterations = 5
num_save = 1

for epoch in range(start_epoch, num_epochs):
    # 训练阶段
    generator.train()
    discriminator.train()
    running_generator_loss = 0.0
    running_discriminator_loss = 0.0
    train_pbar = tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{num_epochs} - Training', unit='batch')
    for i, (img1, img2, img3, gt_img) in enumerate(train_pbar):
        img1, img2, img3, gt_img = img1.to(device), img2.to(device), img3.to(device), gt_img.to(device)

        # 训练判别器多次
        for _ in range(critic_iterations):
            discriminator_optimizer.zero_grad()

            # 真实图像的判别
            real_outputs = discriminator(gt_img)

            # 生成图像的判别
            fake_images = generator(img1, img2, img3)
            fake_outputs = discriminator(fake_images.detach())

            # 判别器总损失，WGAN 判别器最大化真实样本得分减去生成样本得分
            discriminator_loss = -(torch.mean(real_outputs) - torch.mean(fake_outputs))
            discriminator_loss.backward()

            discriminator_optimizer.step()

            # 对判别器的参数进行裁剪，保证 Lipschitz 连续性
            for p in discriminator.parameters():
                p.data.clamp_(-0.01, 0.01)

            running_discriminator_loss += discriminator_loss.item()

        # 训练生成器一次
        generator_optimizer.zero_grad()

        # 生成器的原始损失
        fake_images = generator(img1, img2, img3)
        generator_loss = generator_criterion(fake_images, gt_img)

        # 生成器的 WGAN 损失
        fake_outputs = discriminator(fake_images)
        wgan_loss = -torch.mean(fake_outputs)

        # 生成器总损失
        total_generator_loss = generator_loss + wgan_loss
        total_generator_loss.backward()

        generator_optimizer.step()
        running_generator_loss += total_generator_loss.item()

        avg_generator_loss = running_generator_loss / (i + 1)
        avg_discriminator_loss = running_discriminator_loss / ((i + 1) * critic_iterations)
        train_pbar.set_postfix({'Generator Loss': avg_generator_loss, 'Discriminator Loss': avg_discriminator_loss})

    train_generator_loss = running_generator_loss / len(train_dataloader)
    train_discriminator_loss = running_discriminator_loss / (len(train_dataloader) * critic_iterations)

    # 计算生成器和判别器的梯度范数
    generator_grad_norm = 0
    for p in generator.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            generator_grad_norm += param_norm.item() ** 2
    generator_grad_norm = generator_grad_norm ** 0.5

    discriminator_grad_norm = 0
    for p in discriminator.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            discriminator_grad_norm += param_norm.item() ** 2
    discriminator_grad_norm = discriminator_grad_norm ** 0.5

    print(
        f'Epoch {epoch + 1}, Generator Gradient Norm: {generator_grad_norm}, Discriminator Gradient Norm: {discriminator_grad_norm}')

    # 验证阶段
    generator.eval()
    discriminator.eval()
    running_val_generator_loss = 0.0
    running_val_discriminator_loss = 0.0
    val_pbar = tqdm(val_dataloader, desc=f'Epoch {epoch + 1}/{num_epochs} - Validation', unit='batch')
    with torch.no_grad():
        for img1, img2, img3, gt_img in val_pbar:
            img1, img2, img3, gt_img = img1.to(device), img2.to(device), img3.to(device), gt_img.to(device)

            # 验证判别器
            real_outputs = discriminator(gt_img)
            fake_images = generator(img1, img2, img3)
            fake_outputs = discriminator(fake_images)

            discriminator_loss = -(torch.mean(real_outputs) - torch.mean(fake_outputs))
            running_val_discriminator_loss += discriminator_loss.item()

            # 验证生成器
            generator_loss = generator_criterion(fake_images, gt_img)
            wgan_loss = -torch.mean(fake_outputs)
            total_generator_loss = generator_loss + wgan_loss
            running_val_generator_loss += total_generator_loss.item()

            avg_val_generator_loss = running_val_generator_loss / (val_pbar.n + 1)
            avg_val_discriminator_loss = running_val_discriminator_loss / (val_pbar.n + 1)
            val_pbar.set_postfix(
                {'Val Generator Loss': avg_val_generator_loss, 'Val Discriminator Loss': avg_val_discriminator_loss})

    val_generator_loss = running_val_generator_loss / len(val_dataloader)
    val_discriminator_loss = running_val_discriminator_loss / len(val_dataloader)

    print(
        f'Epoch {epoch + 1}, Train Generator Loss: {train_generator_loss}, Train Discriminator Loss: {train_discriminator_loss}, Val Generator Loss: {val_generator_loss}, Val Discriminator Loss: {val_discriminator_loss}')

    # 检查当前验证损失是否小于最小验证损失
    if val_generator_loss < min_val_loss:
        min_val_loss = val_generator_loss
        # 保存当前生成器的参数
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': generator.state_dict(),
            'optimizer_state_dict': generator_optimizer.state_dict(),
            'scheduler_state_dict': generator_scheduler.state_dict(),
            'learning_rate': generator_optimizer.param_groups[0]['lr']
        }, f'best_generator_EUVP.pth')
        # 保存当前判别器的参数
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': discriminator.state_dict(),
            'optimizer_state_dict': discriminator_optimizer.state_dict(),
            'scheduler_state_dict': discriminator_scheduler.state_dict(),
            'learning_rate': discriminator_optimizer.param_groups[0]['lr']
        }, 'best_discriminator_EUVP.pth')
        # 使用 ANSI 转义序列将输出文本设置为绿色
        print(
            f'\033[92m<Saved best---- models at epoch {epoch + 1} with validation generator loss: {min_val_loss}>\033[0m')

    # 保存每个 epoch 的生成器和判别器
    if epoch % num_save ==0:
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': generator.state_dict(),
            'optimizer_state_dict': generator_optimizer.state_dict(),
            'scheduler_state_dict': generator_scheduler.state_dict(),
            'learning_rate': generator_optimizer.param_groups[0]['lr']
        }, f'generator_epoch_{epoch + 1}_EUVP.pth')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': discriminator.state_dict(),
            'optimizer_state_dict': discriminator_optimizer.state_dict(),
            'scheduler_state_dict': discriminator_scheduler.state_dict(),
            'learning_rate': discriminator_optimizer.param_groups[0]['lr']
        }, f'discriminator_epoch_{epoch + 1}_EUVP.pth')
        print(f'Saved models at epoch {epoch + 1}')

    # 保存最新的生成器和判别器
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': generator.state_dict(),
        'optimizer_state_dict': generator_optimizer.state_dict(),
        'scheduler_state_dict': generator_scheduler.state_dict(),
        'learning_rate': generator_optimizer.param_groups[0]['lr']
    }, f'latest_generator_EUVP.pth')
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': discriminator.state_dict(),
        'optimizer_state_dict': discriminator_optimizer.state_dict(),
        'scheduler_state_dict': discriminator_scheduler.state_dict(),
        'learning_rate': discriminator_optimizer.param_groups[0]['lr']
    }, 'latest_discriminator_EUVP.pth')
    print(f'Saved latest models at epoch {epoch + 1}')

    # 更新学习率
    generator_scheduler.step()
    discriminator_scheduler.step()

print('Training finished.')
