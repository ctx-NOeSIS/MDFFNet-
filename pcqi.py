import os
import cv2
import numpy as np
import scipy.signal
from tqdm import tqdm


def PCQI(img1, img2):
    """计算两幅图像的PCQI值"""
    # 创建高斯窗口
    window = np.outer(cv2.getGaussianKernel(11, 1.5), cv2.getGaussianKernel(11, 1.5).T)
    window /= window.sum()

    # 转换为浮点型以提高计算精度
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    # 计算均值
    mu1 = scipy.signal.convolve2d(img1, window, mode='valid')
    mu2 = scipy.signal.convolve2d(img2, window, mode='valid')

    # 计算方差和协方差
    sigma1_sq = scipy.signal.convolve2d(img1 ** 2, window, mode='valid') - mu1 ** 2
    sigma2_sq = scipy.signal.convolve2d(img2 ** 2, window, mode='valid') - mu2 ** 2
    sigma12 = scipy.signal.convolve2d(img1 * img2, window, mode='valid') - mu1 * mu2

    # 防止负方差
    sigma1_sq = np.maximum(sigma1_sq, 1e-10)
    sigma2_sq = np.maximum(sigma2_sq, 1e-10)

    # PCQI计算公式
    C = 3.0
    phase = (4 / np.pi) * np.arctan((sigma12 + C) / (sigma1_sq + C))
    magnitude = (sigma12 + C) / (np.sqrt(sigma1_sq) * np.sqrt(sigma2_sq) + C)
    exposure = np.exp(-np.abs(mu1 - mu2) / 256.0)

    return np.mean(phase * magnitude * exposure)


def batch_pcqi(ref_dir, dist_dir):
    """批量计算文件夹内成对图像的PCQI平均值"""
    # 获取匹配的文件列表
    valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    ref_files = sorted([f for f in os.listdir(ref_dir) if f.lower().endswith(valid_ext)])
    dist_files = sorted([f for f in os.listdir(dist_dir) if f.lower().endswith(valid_ext)])

    # 验证文件对应关系
    if len(ref_files) != len(dist_files):
        raise ValueError("文件夹内文件数量不匹配")
    if ref_files != dist_files:
        print("警告：文件名不完全对应，将按文件顺序配对")

    pcqi_values = []
    error_log = []

    # 创建进度条
    with tqdm(zip(ref_files, dist_files), total=len(ref_files),
              desc="计算PCQI进度", unit="pair") as pbar:

        for ref_name, dist_name in pbar:
            ref_path = os.path.join(ref_dir, ref_name)
            dist_path = os.path.join(dist_dir, dist_name)

            try:
                # 读取灰度图像
                ref_img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
                dist_img = cv2.imread(dist_path, cv2.IMREAD_GRAYSCALE)

                # 验证图像有效性
                if ref_img is None or dist_img is None:
                    raise ValueError("图像读取失败")

                # 将图像调整为256x256大小
                ref_img = cv2.resize(ref_img, (256, 256), interpolation=cv2.INTER_AREA)
                dist_img = cv2.resize(dist_img, (256, 256), interpolation=cv2.INTER_AREA)

                # 计算PCQI
                pcqi = PCQI(ref_img, dist_img)
                pcqi_values.append(pcqi)

                # 更新进度信息
                pbar.set_postfix(current_pcqi=f"{pcqi:.4f}", errors=len(error_log))

            except Exception as e:
                error_log.append(f"{ref_name} vs {dist_name}: {str(e)}")
                pbar.write(f"错误：处理 {ref_name} 失败 - {str(e)}")

    # 结果统计
    print(f"\n完成处理：{len(pcqi_values)} 对成功，{len(error_log)} 对失败")
    if error_log:
        print("\n错误日志：")
        for log in error_log[:3]:  # 最多显示3条错误
            print(f"  {log}")
        if len(error_log) > 3:
            print(f"  ...（共{len(error_log)}条错误）")

    if not pcqi_values:
        raise ValueError("没有成功计算的图像对")

    return np.mean(pcqi_values)


if __name__ == "__main__":
    # 输入路径配置
    # LSUI
    # folder1 = 'C:/Users\86189\Desktop\database\LSUI/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI\mine" #0.6447
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/funie-gan" #0.6152
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/pugan" #0.6683
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/puie-net" #0.7067
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/ucolor" #0.6199
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/uiec2net" #0.5512
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/u-shape_transformer" #0.6575
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/acdc"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/hlrp"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/mlle"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/spdf"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/untv"

    # EUVP
    # folder1 = 'C:/Users\86189\Desktop\database\EUVP/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = "test_EUVP_81"  # 0.6522
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/funie-gan"#0.6509
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/pugan"#0.6929
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/puie-net"#0.7268
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/ucolor"#0.6381
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/uiec2net"#0.6807
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/u-shape_transformer"#0.6170
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/acdc"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/hlrp"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/mlle"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/spdf"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/untv"

    # UIEBD
    folder1 = 'C:/Users\86189\Desktop\database/UIEBD/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/mine"  # 0.680
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/funie-gan"  # 0.835
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/pugan"  #0.690
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/ucolor"#0.814
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/u-shape_transformer"  #0.448
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/acdc"  #0.970
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/hlrp"#0.243
    folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/mlle"#1.002
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/spdf"#0.716
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/untv"#0.759

    try:
        avg_pcqi = batch_pcqi(folder1, folder2)
        print(f"\n平均PCQI值：{avg_pcqi:.4f}")
    except Exception as e:
        print(f"程序终止：{str(e)}")