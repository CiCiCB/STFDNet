from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import numpy as np
import time
import torch

from lib.utils.opts import opts

from lib.models.stNet import get_det_net, load_model, save_model
from lib.dataset.coco import COCO

import cv2

from progress.bar import Bar

import time

import scipy.io as scio

from test import pre_process, process, post_process, merge_outputs

CONFIDENCE_thres = 0.3
COLORS = [(255, 0, 0)]

FONT = cv2.FONT_HERSHEY_SIMPLEX
def save_txt_file(save_path, detections, file_name):
    # 将 detections 写入 txt 文件
    with open(save_path, 'w') as f:
        for det in detections:
            # 每行数据格式为 [track_id, x1, y1, x2, y2, confidence]
            line = ' '.join([f"{x:.6f}" for x in det])  # 保留小数点后6位
            f.write(line + '\n')

def test(opt, split, modelPath, show_flag, results_name, saveMat=False, saveTxt=True):
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')

    # Logger(opt)
    print(opt.model_name)

    dataset = COCO(opt, split)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

    model = get_det_net({'hm': dataset.num_classes, 'wh': 2, 'reg': 2}, opt.model_name)  # 建立模型
    model = load_model(model, modelPath)
    model = model.cuda()
    model.eval()

    results = {}

    return_time = False
    scale = 1
    num_classes = dataset.num_classes
    max_per_image = opt.K

    if saveTxt:
        save_txt_path_upper = os.path.join(opt.save_results_dir, results_name + '_txt')
        print(opt.save_results_dir)
        if not os.path.exists(save_txt_path_upper):
            os.mkdir(save_txt_path_upper)

    num_iters = len(data_loader)
    bar = Bar('processing', max=num_iters)
    for ind, (img_id, pre_processed_images) in enumerate(data_loader):
        # print(ind)
        if ind > num_iters:
            break

        bar.suffix = '[{0}/{1}]|Tot: {total:} |ETA: {eta:} '.format(
            ind, num_iters, total=bar.elapsed_td, eta=bar.eta_td
        )

        start_time = time.time()

        # Read image
        detection = []
        meta = pre_process(pre_processed_images['input'], scale)
        image = pre_processed_images['input'].cuda()
        img = pre_processed_images['imgOri'].squeeze().numpy()
        if saveTxt:
            file_name = pre_processed_images['file_name']
            # 构建保存 txt 文件的路径
            video_name = file_name[0].split('/')[2]  # 获取视频文件夹名
            frame_name = file_name[0].split('/')[-1].replace('.jpg', '.txt')  # 帧对应的 txt 文件名
            save_txt_folder = os.path.join(save_txt_path_upper, video_name)
            if not os.path.exists(save_txt_folder):
                os.makedirs(save_txt_folder)

        # Detection
        output, dets = process(model, image, return_time)

        # Post process
        dets = post_process(dets, meta, num_classes)
        detection.append(dets)
        ret = merge_outputs(detection, num_classes, max_per_image)

        end_time = time.time()
        # print('process time:', end_time-start_time)

        # Save txt file
        if saveTxt:
            txt_save_path = os.path.join(save_txt_folder, frame_name)
            # 格式化保存的检测结果，假设 detections 为每一帧的目标检测框
            A = np.array(ret[1])
            save_txt_file(txt_save_path, A, frame_name)

        results[img_id.numpy().astype(np.int32)[0]] = ret
        bar.next()
    bar.finish()
    dataset.run_eval(results, opt.save_results_dir, results_name)

if __name__ == '__main__':
    opt = opts().parse()

    split = 'test'

    show_flag = False
    save_flag = 1
    opt.save_dir = opt.save_dir + '/' + opt.datasetname
    if not os.path.exists(opt.save_dir):
        os.makedirs(opt.save_dir)
    opt.save_dir = opt.save_dir + '/' + opt.model_name
    if not os.path.exists(opt.save_dir):
        os.mkdir(opt.save_dir)
    opt.save_results_dir = opt.save_dir + '/results'
    if not os.path.exists(opt.save_results_dir):
        os.mkdir(opt.save_results_dir)

    if opt.load_model != '':
        modelPath = opt.load_model
    else:
        modelPath = './checkpoints/DSFNet.pth'

    print(modelPath)

    results_name = opt.model_name + '_' + modelPath.split('/')[-2] + '_' + modelPath.split('/')[-1].split('.')[0]

    # Pass `saveMat=False` and `saveTxt=True` to only save txt files
    test(opt, split, modelPath, show_flag, results_name, saveMat=False, saveTxt=True)
