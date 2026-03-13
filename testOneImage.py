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

from lib.external.nms import soft_nms

from lib.utils.decode import ctdet_decode
from lib.utils.post_process import ctdet_post_process

import cv2
from lib.models.stNet import get_det_net, load_model
import cv2
import os
import numpy as np
import torch
from progress.bar import Bar

import time

import scipy.io as scio
def test_single_image(opt, image_path, model_path, save_dir):


    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')

    # 载入模型
    model = get_det_net({'hm': 1, 'wh': 2, 'reg': 2}, opt.model_name)
    model = load_model(model, model_path)
    model = model.to(opt.device)
    model.eval()

    # 读取原图并保存一份（用于叠加）
    raw_img = cv2.imread(image_path)
    raw_img = cv2.resize(raw_img, (opt.input_w, opt.input_h))  # resize 到输入大小

    # 图像预处理
    img = raw_img.astype(np.float32) / 255.
    img = img.transpose(2, 0, 1)  # HWC -> CHW
    img = torch.from_numpy(img).unsqueeze(0).to(opt.device)  # [1, C, H, W]
    img = img.unsqueeze(2).repeat(1, 1, 5, 1, 1)  # [1, C, 5, H, W]

    with torch.no_grad():
        output = model(img)[-1]  # 取输出的最后一个阶段
        hm = output['hm'].sigmoid()  # [1, 1, H, W]

    print("模型输出 heatmap 大小：", hm.shape)

    # 取出单通道热力图 [H, W]
    hm_np = hm[0, 0].cpu().numpy()  # shape should be [H, W]
    # # 非线性增强（提升高亮区域视觉效果）
    # hm_np = np.power(hm_np, 0.5)  # gamma < 1 提高对比度
    # 归一化并转为 0-255 灰度图
    heatmap_gray = cv2.normalize(hm_np, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_gray = np.uint8(heatmap_gray)

    # 调整大小到 1024x1024（输入大小）
    heatmap_resized = cv2.resize(heatmap_gray, (opt.input_w, opt.input_h))

    # 伪彩色热力图
    heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

    # 保存伪彩色图
    os.makedirs(save_dir, exist_ok=True)
    heatmap_path = os.path.join(save_dir, "heatmap.jpg")
    cv2.imwrite(heatmap_path, heatmap_color)

    # 叠加图：原图 + 热力图
    overlay = cv2.addWeighted(raw_img, 0.6, heatmap_color, 0.4, 0)
    overlay_path = os.path.join(save_dir, "overlay.jpg")
    cv2.imwrite(overlay_path, overlay)

    print(f"热力图保存至: {heatmap_path}")
    print(f"叠加图保存至: {overlay_path}")


if __name__ == '__main__':
    opt = opts().parse()
    opt.input_w = 1024
    opt.input_h = 1024

    image_path = "E:/data/CF_viso/RsCarData/images/test1024/008/img/000026.jpg"  # 替换为你想测试的图片路径
    model_path = opt.load_model or './checkpoints/DSFNet.pth'
    save_dir = './heatmap_output'  # 保存热力图的目录

    test_single_image(opt, image_path, model_path, save_dir)
