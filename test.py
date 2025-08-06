import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torchvision.utils import save_image
from nets.tryment import *
from nets.loss_func import *

# 自定义数据集类
class CustomDataset(Dataset):
    def __init__(self, folder1, folder2, folder3, gt_folder, transform=None):
        self.folder1 = folder1
        self.folder2 = folder2
        self.folder3 = folder3
        self.gt_folder = gt_folder
        self.transform = transform
        # 获取 folder1 中所有图像文件名（去除后缀）
        self.image_names = [os.path.splitext(f)[0] for f in os.listdir(folder1) if f.endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        # 读取第一个文件夹中的图像
        img1_path = os.path.join(self.folder1, f'{image_name}.jpg')
        img1 = Image.open(img1_path).convert('RGB')
        # 读取第二个文件夹中加 _pred_alb 后缀的图像
        img2_path = os.path.join(self.folder2, f'{image_name}_pred_alb.png')
        img2 = Image.open(img2_path).convert('RGB')
        # 读取第三个文件夹中加 _pred_shd 后缀的图像
        img3_path = os.path.join(self.folder3, f'{image_name}_pred_shd.png')
        img3 = Image.open(img3_path).convert('RGB')
        # 读取 ground truth 文件夹中的图像
        gt_img_path = os.path.join(self.gt_folder, f'{image_name}.jpg')
        gt_img = Image.open(gt_img_path).convert('RGB')

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            img3 = self.transform(img3)
            gt_img = self.transform(gt_img)

        return img1, img2, img3, gt_img, image_name

# 数据预处理
# 去掉归一化操作，只保留将图像转换为张量的操作
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# 定义测试集文件夹路径
# test_folder1 = 'UIEBD/test/original'
# test_folder2 = 'UIEBD/test/reflectance'
# test_folder3 = 'UIEBD/test/shading'
# test_gt_folder = 'UIEBD/test/groundtruth'

test_folder1 = 'C:/Users\86189\Desktop\database\EUVP/test\original'
test_folder2 = 'C:/Users\86189\Desktop\database\EUVP/test/reflectance'
test_folder3 = 'C:/Users\86189\Desktop\database\EUVP/test/shading'
test_gt_folder = 'C:/Users\86189\Desktop\database\EUVP/test/groundtruth'

# 创建测试集和数据加载器
test_dataset = CustomDataset(test_folder1, test_folder2, test_folder3, test_gt_folder, transform=transform)
batch_size = 32
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 初始化模型
model = NOeSIS()

# 加载训练好的模型权重
model_path = 'latest_generator_EUVP.pth'  # 请替换为实际的模型文件路径
checkpoint = torch.load(model_path)
model_state_dict = checkpoint['model_state_dict']
model.load_state_dict(model_state_dict)

# 定义损失函数
criterion = nn.MSELoss()

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 创建保存图片的文件夹
output_folder = 'test_EUVP'
os.makedirs(output_folder, exist_ok=True)

# 测试模型
model.eval()
running_test_loss = 0.0
with torch.no_grad():
    for img1, img2, img3, gt_img, image_names in test_dataloader:
        img1, img2, img3, gt_img = img1.to(device), img2.to(device), img3.to(device), gt_img.to(device)

        outputs = model(img1, img2, img3)
        loss = criterion(outputs, gt_img)

        running_test_loss += loss.item()

        for i in range(len(image_names)):
            image_name = image_names[i]
            # 保存模型输出的图片
            output_img_path = os.path.join(output_folder, f'{image_name}.jpg')
            save_image(outputs[i].cpu(), output_img_path)

            # # 保存输入的第一张图片（可选）
            # input_img1_path = os.path.join(output_folder, f'{image_name}_input1.jpg')
            # save_image(img1[i].cpu(), input_img1_path)

            # # 保存 ground truth 图片（可选）
            # gt_img_path = os.path.join(output_folder, f'{image_name}_gt.jpg')
            # save_image(gt_img[i].cpu(), gt_img_path)

test_loss = running_test_loss / len(test_dataloader)
print(f'Test Loss: {test_loss}')