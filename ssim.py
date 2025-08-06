import cv2
import os
from skimage.metrics import structural_similarity as ssim
import numpy as np


def calculate_ssim(img1, img2):
    """
    计算两张图像之间的 SSIM
    :param img1: 第一张图像
    :param img2: 第二张图像
    :return: SSIM 值
    """
    # 将图像转换为灰度图，因为 SSIM 通常在灰度图上计算
    gray_img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray_img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 计算 SSIM
    score = ssim(gray_img1, gray_img2)
    return score


def read_images_and_calculate_avg_ssim(folder1, folder2):
    """
    读取两个文件夹内的所有图片，并计算它们之间的平均 SSIM
    :param folder1: 第一个文件夹路径，包含参考图像
    :param folder2: 第二个文件夹路径，包含处理后图像
    :return: 平均 SSIM 值
    """
    ssim_values = []

    # 获取第一个文件夹内的所有图像文件
    image_files1 = [f for f in os.listdir(folder1) if f.endswith(('.png', '.jpg', '.jpeg'))]

    # 构建第二个文件夹中所有图像文件的字典（不含扩展名）
    image_files2_dict = {}
    for f in os.listdir(folder2):
        if f.endswith(('.png', '.jpg', '.jpeg')):
            name, ext = os.path.splitext(f)
            image_files2_dict[name] = f

    for image_file in image_files1:
        # 获取第一个文件夹中图像的文件名（不含扩展名）
        name1, _ = os.path.splitext(image_file)

        # 检查第二个文件夹中是否存在对应的图像文件（只需要名称相同，后缀可以不同）
        if name1 in image_files2_dict:
            # 构建图像文件的完整路径
            img1_path = os.path.join(folder1, image_file)
            img2_path = os.path.join(folder2, image_files2_dict[name1])

            # 读取图像
            img1 = cv2.imread(img1_path, cv2.IMREAD_UNCHANGED)
            img2 = cv2.imread(img2_path, cv2.IMREAD_UNCHANGED)

            # 检查图像是否成功读取
            if img1 is not None and img2 is not None:
                # 将第一张图像resize为256x256
                img1 = cv2.resize(img1, (256, 256))

                # 确保第二张图像也是256x256
                img2 = cv2.resize(img2, (256, 256))

                # 计算 SSIM
                ssim_score = calculate_ssim(img1, img2)
                ssim_values.append(ssim_score)
                print(f"已计算 {image_file} 和 {image_files2_dict[name1]} 的 SSIM: {ssim_score}")
            else:
                print(f"无法读取图像: {img1_path} 或 {img2_path}")
        else:
            print(f"第二个文件夹中不存在名称匹配的图像: {image_file}")

    # 计算平均 SSIM
    if len(ssim_values) > 0:
        avg_ssim = np.mean(ssim_values)
        return avg_ssim
    else:
        print("没有有效的图像对来计算 SSIM。")
        return None


# 示例使用
# LSUI数据集
# folder1 = 'C:/Users\86189\Desktop\database\LSUI/test\groundtruth'  # 替换为实际的文件夹路径
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI\mine"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/funie-gan"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/pugan"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/puie-net"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/ucolor"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/uiec2net"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/u-shape_transformer"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/acdc"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/hlrp"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/mlle"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/spdf"
# folder2 = "C:/Users/86189\Desktop/result_image\LSUI/untv"

# EUVP数据集
folder1 = 'C:/Users\86189\Desktop\database\EUVP/test\groundtruth'  # 替换为实际的文件夹路径
# folder2 = ("/root/autodl-tmp/NOeSIS/test_EUVP_100")#0.8728547063450246
folder2 = ("C:/Users\86189\Desktop/result_image\EUVP/test_EUVP_nossim")#0.86
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/funie-gan"#0.798375476989751
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/pugan"#0.8638301365120503
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/ucolor"#0.8719793890205013
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/u-shape_transformer"#0.828982213548606
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/acdc"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/hlrp"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/mlle"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/spdf"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/untv"

# UIEBD数据集
# folder1 = '/root/autodl-tmp/NOeSIS/UIEBD/test/groundtruth'  # 替换为实际的文件夹路径
# folder2 = ("test_UIEBD_")  #401 0.823
# folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/funie-gan"#0.854
# folder2 = "C:\cvwork\PUGAN_TIP2023-main\samples"#0.785
# folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/ucolor"#0.892
# folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/u-shape_transformer"#0.674
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/acdc"#0.805
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/hlrp"#0.315
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/mlle"#0.832
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/spdf"#0.878
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/untv"#0.692


avg_ssim = read_images_and_calculate_avg_ssim(folder1, folder2)
if avg_ssim is not None:
    print(f"平均 SSIM: {avg_ssim}")