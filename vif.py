import os
import numpy as np
from PIL import Image
from sewar.full_ref import vifp  # 需要安装sewar库
from tqdm import tqdm


def calculate_vifs(ref_dir, dist_dir):
    """计算两个文件夹内成对图像的VIF平均值"""
    # 支持的图像格式扩展
    img_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp', '.gif')

    # 获取文件列表并排序
    ref_files = sorted([f for f in os.listdir(ref_dir) if f.lower().endswith(img_extensions)])
    dist_files = sorted([f for f in os.listdir(dist_dir) if f.lower().endswith(img_extensions)])

    # 验证文件数量匹配
    if len(ref_files) != len(dist_files):
        raise ValueError("参考图和失真图数量不匹配")

    vif_scores = []
    for ref_f, dist_f in tqdm(zip(ref_files, dist_files), total=len(ref_files)):
        try:
            # 读取图像
            ref_img = Image.open(os.path.join(ref_dir, ref_f)).convert('RGB')
            dist_img = Image.open(os.path.join(dist_dir, dist_f)).convert('RGB')

            # 调整图像大小为256x256
            ref_img = ref_img.resize((256, 256), Image.Resampling.LANCZOS)
            dist_img = dist_img.resize((256, 256), Image.Resampling.LANCZOS)

            # 转换为numpy数组
            ref_arr = np.array(ref_img)
            dist_arr = np.array(dist_img)

            # 计算VIF指标
            vif_value = vifp(ref_arr, dist_arr)
            vif_scores.append(vif_value)

        except Exception as e:
            print(f"处理{ref_f}和{dist_f}时出错：{str(e)}")

    if not vif_scores:
        raise ValueError("没有成功计算的图像对")

    return np.mean(vif_scores)


if __name__ == "__main__":
    # LSUI
    # folder1 = 'C:/Users\86189\Desktop\database\LSUI/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI\mine" #0.4114
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/funie-gan" #0.3379
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/pugan" #0.3849
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/puie-net" #0.4414
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/ucolor" #0.4021
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/uiec2net" #0.3766
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/u-shape_transformer" #0.4272
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/acdc"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/hlrp"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/mlle"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/spdf"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/untv"

    # EUVP
    # folder1 = 'C:/Users\86189\Desktop\database\EUVP/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = "test_EUVP_122"  #100 0.4045 #81 0.4056
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/funie-gan"#0.3378
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/pugan"#0.3900
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/puie-net"#0.4378
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/ucolor"#0.4053
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/uiec2net"#0.4095
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/u-shape_transformer"#0.3892
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/acdc"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/hlrp"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/mlle"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/spdf"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/untv"

    # UIEBD数据集
    # folder1 = 'C:/Users\86189\Desktop\database/UIEBD/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = ("test_UIEBD_230")  # 0.382
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/funie-gan"#0.409
    # folder2 = "C:\cvwork\PUGAN_TIP2023-main\samples"#0.333
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/ucolor"#0.493
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/u-shape_transformer"#0.302
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/acdc"  #0.515
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/hlrp"#0.098
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/mlle"#0.514
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/spdf"#0.507
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/untv"#0.328

    print("开始计算平均VIF...")
    try:
        avg_vif = calculate_vifs(folder1, folder2)
        print(f"\n平均VIF值：{avg_vif:.4f}")
    except Exception as e:
        print(f"发生错误：{str(e)}")