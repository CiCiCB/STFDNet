import os

def add_first_column_to_txt_files(root_dir):
    # 遍历根目录及其子文件夹
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            # 只处理.txt文件
            if file.endswith(".txt"):
                file_path = os.path.join(subdir, file)
                with open(file_path, 'r') as f:
                    lines = f.readlines()

                # 在每一行前加上1
                modified_lines = []
                for line in lines:
                    # 去掉行末的换行符，并在每一行前加上 "1,"
                    modified_lines.append('1 ' + line.strip() + '\n')

                # 写回修改后的内容到文件
                with open(file_path, 'w') as f:
                    f.writelines(modified_lines)
                print(f"修改完成: {file_path}")

# 调用函数，传入目标路径
root_directory = "./weights/rsdata/DSFNet_Fre/weights2025_02_18_16_10_53/rsdata/DSFNet_Fre/results/DSFNet_Fre_weights2024_11_27_16_08_31_model_15_txt"  # 替换为实际的文件夹路径
add_first_column_to_txt_files(root_directory)
