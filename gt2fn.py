import os


def convert_to_frame_txt(input_folder, output_folder):
    # 遍历每个视频文件夹
    for video_folder in os.listdir(input_folder):
        video_path = os.path.join(input_folder, video_folder)

        # 检查是否为文件夹
        if os.path.isdir(video_path):
            # 创建一个对应的输出文件夹
            output_video_folder = os.path.join(output_folder, video_folder)
            os.makedirs(output_video_folder, exist_ok=True)

            # 处理每个视频的真值文件
            gt_file_path = os.path.join(video_path, "gt.txt")
            if not os.path.exists(gt_file_path):
                print(f"没有找到 {video_folder} 的 gt.txt 文件。")
                continue

            with open(gt_file_path, 'r') as f:
                lines = f.readlines()

            # 存储每一帧的检测结果
            frame_dict = {}

            # 解析每一行数据
            for line in lines:
                data = line.strip().split(',')

                # frame_id = int(data[0])  # 帧编号
                # track_id = int(data[1])  # 轨迹编号
                # cx = float(data[2])  # 中心点 x 坐标
                # cy = float(data[3])  # 中心点 y 坐标
                # width = float(data[4])  # 宽度
                # height = float(data[5])  # 高度
                # visibility = int(data[6])  # 可见性
                # label = int(data[7])  # 标签（这里固定为1）
                # confidence = 1.0  # 置信度（可以根据需要修改）
                #
                # # 计算左上角和右下角坐标
                # x1 = int(cx - width / 2)
                # y1 = int(cy - height / 2)
                # x2 = int(cx + width / 2)
                # y2 = int(cy + height / 2)

                frame_id = int(data[0])  # 帧编号
                track_id = int(data[1])  # 轨迹编号
                x1 = int(data[2])  # 左上角 x 坐标
                y1 = int(data[3])  # 左上角 y 坐标
                width = int(data[4])  # 宽度
                height = int(data[5])  # 高度
                visibility = int(data[6])  # 可见性
                label = int(data[7])  # 标签（这里固定为1）
                confidence = 1.0  # 置信度（可以根据需要修改）

                # 计算右下角坐标
                x2 = x1 + width
                y2 = y1 + height

                # 如果该帧还没有记录过，初始化一个空列表
                if frame_id not in frame_dict:
                    frame_dict[frame_id] = []

                # 添加此目标的检测结果到该帧
                frame_dict[frame_id].append(f"{label} {x1} {y1} {x2} {y2} {confidence}\n")

            # 保存每一帧的检测结果到文件
            for frame_id, detections in frame_dict.items():
                frame_txt_path = os.path.join(output_video_folder, f"{frame_id:06d}.txt")
                with open(frame_txt_path, 'w') as f:
                    f.writelines(detections)
                print(f"保存文件: {frame_txt_path}")


# 调用函数，传入输入输出文件夹路径
input_folder = "E:/data/CF_viso/RsCarData/images/test1024/"  # 输入文件夹，包含视频的gt.txt
output_folder = "./gt"  # 输出文件夹
convert_to_frame_txt(input_folder, output_folder)
