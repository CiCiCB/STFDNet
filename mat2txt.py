import os
import scipy.io
import numpy as np

# 定义源目录和目标目录
base_dir = 'weights/rsdata/DSFNet_Fre/weights2025_02_18_16_10_53/rsdata/DSFNet_Fre/results/DSFNet_Fre_weights2024_11_27_16_08_31_model_15_mat'
converted_base_dir = 'weights/rsdata/DSFNet_Fre/weights2025_02_18_16_10_53/rsdata/DSFNet_Fre/results/DSFNet_Fre_weights2024_11_27_16_08_31_model_15_txt'  # 新的保存目录

# 创建目标目录结构
if not os.path.exists(converted_base_dir):
    os.makedirs(converted_base_dir)

# 遍历 base_dir 下所有的子目录（视频文件夹）
for video_dir in os.listdir(base_dir):
    video_path = os.path.join(base_dir, video_dir)

    # 确保是目录
    if os.path.isdir(video_path):

        # 在目标目录中创建与视频文件夹相同的子目录
        converted_video_dir = os.path.join(converted_base_dir, video_dir)
        if not os.path.exists(converted_video_dir):
            os.makedirs(converted_video_dir)

        # 遍历视频文件夹下所有的 .mat 文件
        for mat_file in os.listdir(video_path):
            if mat_file.endswith('.mat'):
                mat_path = os.path.join(video_path, mat_file)

                # 读取 .mat 文件
                mat_data = scipy.io.loadmat(mat_path)

                # 假设变量 A 存在
                if 'A' in mat_data:
                    A = mat_data['A']
                    # 构建 .txt 文件路径（保存在新的目录中）
                    txt_filename = mat_file.replace('.mat', '.txt')
                    txt_path = os.path.join(converted_video_dir, txt_filename)

                    A_cleaned = A[np.all(A >= 0, axis=1)]  # 保留所有坐标大于等于0的目标
                    A_cleaned = A_cleaned[~np.isnan(A_cleaned).any(axis=1)]  # 保留没有 NaN 的目标
                    # 四舍五入到小数点后 6 位
                    A_cleaned_rounded = np.round(A_cleaned, decimals=1)
                    # 保存四舍五入后的数据
                    np.savetxt(txt_path, A_cleaned_rounded, fmt='%.6f')
                    np.savetxt(txt_path, A, fmt='%.6f')  # 你可以调整格式

                    print(f"Converted {mat_path} to {txt_path}")
