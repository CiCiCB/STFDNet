import os, cv2, tqdm, shutil
import numpy as np


def xywh2xyxy(box):
    box[:, 0] = box[:, 0] - box[:, 2] / 2
    box[:, 1] = box[:, 1] - box[:, 3] / 2
    box[:, 2] = box[:, 0] + box[:, 2]
    box[:, 3] = box[:, 1] + box[:, 3]
    return box


def iou(box1, box2):
    # box1 = box1[:, :-1]  # 删掉最后一列
    x11, y11, x12, y12 = np.split(box1, 4, axis=1)
    x21, y21, x22, y22 = np.split(box2, 4, axis=1)

    xa = np.maximum(x11, np.transpose(x21))
    xb = np.minimum(x12, np.transpose(x22))
    ya = np.maximum(y11, np.transpose(y21))
    yb = np.minimum(y12, np.transpose(y22))

    area_inter = np.maximum(0, (xb - xa + 1)) * np.maximum(0, (yb - ya + 1))

    area_1 = (x12 - x11 + 1) * (y12 - y11 + 1)
    area_2 = (x22 - x21 + 1) * (y22 - y21 + 1)
    area_union = area_1 + np.transpose(area_2) - area_inter

    iou = area_inter / area_union
    return iou


def draw_box(img, box, color):
    cv2.rectangle(img, (int(box[0]-4), int(box[1]-4)), (int(box[2]+4), int(box[3]+4)), color, thickness=2)
    return img


if __name__ == '__main__':
    postfix = 'jpg'
    img_path = 'E:/data/CF_viso/RsCarData/images/test1024/002/img1'
    label_path = './gt/002/'
    predict_path = 'weights/rsdata/DSFNet_Fre/weights2025_02_18_16_10_53/rsdata/DSFNet_Fre/results/DSFNet_Fre_weights2024_11_27_16_08_31_model_15_txt/002'
    save_path = 'vis/GoDec-002'
    # gt_save_path = './vis/gt/009'  # 新增保存GT框的路径
    classes = 1
    detect_color, missing_color, error_color = (0, 255, 0), (0, 0, 255), (255, 0, 0)
    iou_threshold = 0.5
    confidence_threshold = 0.2

    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    os.makedirs(save_path, exist_ok=True)

    # if os.path.exists(gt_save_path):
    #     shutil.rmtree(gt_save_path)
    # os.makedirs(gt_save_path, exist_ok=True)

    all_right_num, all_missing_num, all_error_num = 0, 0, 0
    with open('result.txt', 'w') as f_w:
        for path in tqdm.tqdm(os.listdir(label_path)):
            # 这里修改了文件名的处理方式，确保支持6位数文件名
            file_name = path[:-4]  # 去除文件后缀
            image = cv2.imread(f'{img_path}/{file_name.zfill(6)}.{postfix}')
            if image is None:
                print(f'image:{img_path}/{file_name.zfill(6)}.{postfix} not found.', file=f_w)
            h, w = image.shape[:2]

            try:
                with open(f'{predict_path}/{file_name.zfill(6)}.txt') as f:
                    pred = np.array(list(map(lambda x: np.array(x.strip().split(), dtype=np.float32), f.readlines())))
                    pred = pred[pred[:, -1] >= confidence_threshold]
                    pred = list(pred)
            except:
                pred = []

            try:
                with open(f'{label_path}/{file_name.zfill(6)}.txt') as f:
                    label = np.array(list(map(lambda x: np.array(x.strip().split(), dtype=np.float32), f.readlines())))
            except:
                print(f'label path:{label_path}/{file_name.zfill(6)}.txt (not found or no target).', file=f_w)

            right_num, missing_num, error_num = 0, 0, 0
            label_id, pred_id = list(range(label.shape[0])), [] if len(pred) == 0 else list(range(len(pred)))

            # 处理GT框并保存到 gt_save_path
            image_gt = image.copy()  # 复制原始图像用于保存GT框
            for i in range(label.shape[0]):
                image_gt = draw_box(image_gt, label[i][1:5], detect_color)  # 使用专门的颜色绘制GT框

            # # 保存包含GT框的图像到 vis/gt 目录
            # cv2.imwrite(f'{gt_save_path}/{file_name.zfill(6)}.{postfix}', image_gt)

            # 处理预测框并在原始图像上进行比较和绘制
            label_id, pred_id = list(range(label.shape[0])), [] if len(pred) == 0 else list(range(len(pred)))
            # 修改后的匹配逻辑

            pred_matched = [False] * len(pred)  # 标记预测框是否已匹配

            for i in range(label.shape[0]):
                if sum(pred_matched) == len(pred):
                    break  # 所有预测框已匹配

                # 仅处理未匹配的预测框
                current_pred_indices = [idx for idx, matched in enumerate(pred_matched) if not matched]
                current_pred = np.array([pred[idx] for idx in current_pred_indices])

                if len(current_pred) == 0:
                    break

                # 计算 IoU
                ious = iou(label[i:i + 1, 1:-1], current_pred[:, 1:5])[0]
                ious_argsort = ious.argsort()[::-1]  # 降序排序

                missing = True
                for j in ious_argsort:
                    if ious[j] < iou_threshold:
                        break

                    original_idx = current_pred_indices[j]  # 映射回原始索引
                    if label[i, 0] == pred[original_idx][0]:
                        # 绘制绿色框（TP）
                        image = draw_box(image, pred[original_idx][1:5], detect_color)
                        pred_matched[original_idx] = True
                        missing = False
                        right_num += 1
                        break  # 仅匹配最高 IoU 的预测框

                if missing:
                    # 绘制红色框（FN）
                    image = draw_box(image, label[i][1:5], missing_color)
                    missing_num += 1

            # 处理未匹配的预测框（FP，蓝色）
            for idx in range(len(pred)):
                if not pred_matched[idx]:
                    image = draw_box(image, pred[idx][1:5], error_color)
                    error_num += 1

            all_right_num, all_missing_num, all_error_num = all_right_num + right_num, all_missing_num + missing_num, all_error_num + error_num
            cv2.imwrite(f'{save_path}/{file_name.zfill(6)}.{postfix}', image)
            print(f'name:{file_name.zfill(6)} right:{right_num} missing:{missing_num} error:{error_num}', file=f_w)

        print(f'all_result: right:{all_right_num} missing:{all_missing_num} error:{all_error_num}', file=f_w)