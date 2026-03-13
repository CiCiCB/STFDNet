
import os, cv2, tqdm, shutil
import numpy as np

def draw_box(img, box, color):
    cv2.rectangle(img, (int(box[0] - 4), int(box[1] - 4)), (int(box[2] + 4), int(box[3] + 4)), color, thickness=2)
    return img

if __name__ == '__main__':
    postfix = 'jpg'
    img_path = 'E:/data/CF_viso/RsCarData/images/test1024/002/img1'
    label_path = './gt/002/'
    predict_path = 'weights/rsdata/DSFNet_All/results/convertedTxt/002'
    save_path = 'vis/GtandTp2-002'
    classes = 1
    gt_color = (0, 255, 0)     # 绿色表示GT框
    pred_color = (0, 0, 255)   # 红色表示所有预测框
    confidence_threshold = 0.25  # 仍保留置信度过滤

    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    os.makedirs(save_path, exist_ok=True)

    with open('result.txt', 'w') as f_w:
        for path in tqdm.tqdm(os.listdir(label_path)):
            file_name = path[:-4]
            image = cv2.imread(f'{img_path}/{file_name.zfill(6)}.{postfix}')
            if image is None:
                print(f'image:{img_path}/{file_name.zfill(6)}.{postfix} not found.', file=f_w)
                continue

            # 读取预测结果（仅过滤低置信度）
            try:
                with open(f'{predict_path}/{file_name.zfill(6)}.txt') as f:
                    pred = np.array([np.array(line.strip().split(), dtype=np.float32) for line in f])
                    pred = pred[pred[:, -1] >= confidence_threshold]  # 根据置信度过滤
            except:
                pred = []

            # 读取GT标签
            try:
                with open(f'{label_path}/{file_name.zfill(6)}.txt') as f:
                    label = np.array([np.array(line.strip().split(), dtype=np.float32) for line in f])
            except:
                label = np.array([])

            # 绘制所有GT框（绿色）
            for i in range(len(label)):
                gt_box = label[i][1:5]
                image = draw_box(image, gt_box, gt_color)

            # 绘制所有预测框（红色）
            for p in pred:
                pred_box = p[1:5]
                image = draw_box(image, pred_box, pred_color)

            # 保存结果（不统计数量）
            cv2.imwrite(f'{save_path}/{file_name.zfill(6)}.{postfix}', image)
            print(f'name:{file_name.zfill(6)} saved.', file=f_w)  # 仅记录保存状态