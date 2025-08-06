import cv2
import os
import numpy as np


def calculate_psnr(img1, img2):
    """
    计算两张图像之间的 PSNR
    :param img1: 第一张图像
    :param img2: 第二张图像
    :return: PSNR 值
    """
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))


def read_images_and_calculate_avg_psnr(folder1, folder2):
    """
    读取两个文件夹内的所有图片，并计算它们之间的平均 PSNR
    :param folder1: 第一个文件夹路径，包含参考图像
    :param folder2: 第二个文件夹路径，包含处理后图像
    :return: 平均 PSNR 值
    """
    psnr_values = []

    # 支持的所有图像格式
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp', '.gif']

    # 获取第一个文件夹内的所有图像文件及其不带扩展名的名称
    ref_images = {}
    for f in os.listdir(folder1):
        if any(f.lower().endswith(ext) for ext in image_extensions):
            file_name = os.path.splitext(f)[0]
            ref_images[file_name] = f

    # 遍历参考图像，查找第二个文件夹中对应的图像
    for name, ref_file in ref_images.items():
        # 构建参考图像的完整路径
        img1_path = os.path.join(folder1, ref_file)

        # 在第二个文件夹中查找同名图像（不考虑扩展名）
        found = False
        for f in os.listdir(folder2):
            if os.path.splitext(f)[0] == name and any(f.lower().endswith(ext) for ext in image_extensions):
                img2_path = os.path.join(folder2, f)
                found = True
                try:
                    # 读取图像
                    img1 = cv2.imread(img1_path)
                    img2 = cv2.imread(img2_path)

                    # 检查图像是否成功读取
                    if img1 is not None and img2 is not None:
                        # 将图像调整为256×256大小
                        img1 = cv2.resize(img1, (256, 256), interpolation=cv2.INTER_LANCZOS4)
                        img2 = cv2.resize(img2, (256, 256), interpolation=cv2.INTER_LANCZOS4)

                        # 计算 PSNR
                        psnr = calculate_psnr(img1, img2)
                        psnr_values.append(psnr)
                    else:
                        print(f"无法读取图像: {img1_path} 或 {img2_path}")
                except Exception as e:
                    print(f"处理图像时出错 {ref_file} 和 {f}: {str(e)}")
                break

        if not found:
            print(f"第二个文件夹中未找到与 {ref_file} 对应的图像")

    # 计算平均 PSNR
    if len(psnr_values) > 0:
        avg_psnr = np.mean(psnr_values)
        return avg_psnr
    else:
        print("没有有效的图像对来计算 PSNR。")
        return None


# 示例使用
# LSUI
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

# EUVP
folder1 = 'C:/Users\86189\Desktop\database\EUVP/test\groundtruth'  # 替换为实际的文件夹路径
# folder2 = "test_EUVP_81"#29.492786144933998
folder2 = ("C:/Users\86189\Desktop/result_image\EUVP/test_EUVP_nossim")#29.4
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/funie-gan"#28.933191018591383
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/pugan"#28.966611659478684
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/puie-net"#29.154855948090635
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/ucolor"#29.06965673143776
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/uiec2net"#29.195959539517023
# folder2 = "C:/Users\86189\Desktop/result_image\EUVP/u-shape_transformer"#28.55906392024943
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/acdc"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/hlrp"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/mlle"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/spdf"
# folder2 = "C:/Users/86189\Desktop/result_image\EUVP/untv"

# UIEBD数据集
# folder1 = '/root/autodl-tmp/NOeSIS/UIEBD/test/groundtruth'  # 替换为实际的文件夹路径
# folder2 = ("test_UIEBD_lsui")#401 28.553
# folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/funie-gan"#28.329
# folder2 = "C:\cvwork\PUGAN_TIP2023-main\samples"  #28.432
# folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/ucolor"#28.539
# folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/u-shape_transformer"#27.881
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/acdc"#28.219
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/hlrp"#27.964
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/mlle"#28.499
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/spdf"#28.814
# folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/untv"#28.183

avg_psnr = read_images_and_calculate_avg_psnr(folder1, folder2)
if avg_psnr is not None:
    print(f"平均 PSNR: {avg_psnr:.4f} dB")