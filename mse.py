import os
import numpy as np
from PIL import Image
from tqdm import tqdm


def normalized_mse(img1, img2):
    """归一化到[0,1]范围的MSE计算"""
    arr1 = np.array(img1, dtype=np.float32) / 255.0
    arr2 = np.array(img2, dtype=np.float32) / 255.0
    return np.mean(np.square(arr1 - arr2))


def calculate_avg_mse(ref_dir, dist_dir):
    valid_ext = ('.jpg', '.jpeg', '.png')

    # 提取文件名(不含扩展名)并构建完整文件路径映射
    ref_files_map = {os.path.splitext(f)[0]: f
                     for f in os.listdir(ref_dir)
                     if f.lower().endswith(valid_ext)}

    dist_files_map = {os.path.splitext(f)[0]: f
                      for f in os.listdir(dist_dir)
                      if f.lower().endswith(valid_ext)}

    # 找出共同的文件名
    common_names = set(ref_files_map.keys()) & set(dist_files_map.keys())

    if not common_names:
        raise ValueError("两个目录中没有找到匹配的文件名")

    print(f"找到 {len(common_names)} 对匹配的图像")
    mse_values = []

    with tqdm(sorted(common_names), desc="计算MSE", unit="pair") as pbar:
        for name in pbar:
            ref_f = ref_files_map[name]
            dist_f = dist_files_map[name]

            ref_path = os.path.join(ref_dir, ref_f)
            dist_path = os.path.join(dist_dir, dist_f)

            try:
                # 打开图像并调整为256×256
                ref_img = Image.open(ref_path).convert('RGB').resize((256, 256))
                dist_img = Image.open(dist_path).convert('RGB').resize((256, 256))

                mse = normalized_mse(ref_img, dist_img)
                mse_values.append(mse)
                pbar.set_postfix(current_mse=f"{mse:.4f}")
            except Exception as e:
                print(f"处理 {name} 失败: {str(e)}")

    return np.mean(mse_values)


if __name__ == "__main__":
    # LSUI
    # folder1 = 'C:/Users\86189\Desktop\database\LSUI/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI\mine" #0.003765
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/funie-gan" #0.006842
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/pugan" #0.005954
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/puie-net" #0.004999
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/ucolor" #0.012508
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/uiec2net" #0.014899
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/u-shape_transformer" #0.004809
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/acdc"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/hlrp"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/mlle"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/spdf"
    # folder2 = "C:/Users/86189\Desktop/result_image\LSUI/untv"

    # EUVP
    folder1 = 'C:/Users\86189\Desktop\database\EUVP/test\groundtruth'  # 替换为实际的文件夹路径
    folder2 = ("C:/Users\86189\Desktop/result_image\EUVP/test_EUVP_nossim")  # 29.4
    # folder2 = "test_EUVP_81"  # 0.004832
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/funie-gan"#0.009621
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/pugan"#0.008242
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/puie-net"#0.006204
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/ucolor"#0.006629
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/uiec2net"#0.005718
    # folder2 = "C:/Users\86189\Desktop/result_image\EUVP/u-shape_transformer"#0.010011
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/acdc"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/hlrp"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/mlle"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/spdf"
    # folder2 = "C:/Users/86189\Desktop/result_image\EUVP/untv"

    # UIEBD
    # folder1 = 'C:/Users\86189\Desktop\database/UIEBD/test\groundtruth'  # 替换为实际的文件夹路径
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/mine"  #0.012
    # folder2 = ("test_UIEBD_401")
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/funie-gan"  # 0.0146
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/pugan"  #0.012
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/ucolor"#0.016
    # folder2 = "C:/Users\86189\Desktop/result_image/UIEBD/u-shape_transformer"  #0.035
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/acdc"  # 0.023
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/hlrp"#0.046
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/mlle"#0.020
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/spdf"#0.012
    # folder2 = "C:/Users/86189\Desktop/result_image/UIEBD/untv"#0.021

    avg_mse = calculate_avg_mse(folder1, folder2)
    print(f"归一化平均MSE: {avg_mse:.6f}")
    print(f"PSNR: {10 * np.log10(1.0 / avg_mse):.2f} dB")