import cv2
import torch
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import gc
import time

from DSFNet_All import DLASeg  # 替换为你的模型路径


# ===================== 参数配置 =====================
image_path = "E:/data/CF_viso/RsCarData/images/test1024/008/img/000026.jpg"  # ← 替换为你自己的图片路径
model_weight_path = "C:/code/Moving-object-detection-DSFNet-main/checkpoints/DSFNet.pth"  # ← 替换为你模型的权重
save_dir = "./feature_maps"
nframes = 5
# ===================================================

# 图像预处理
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

def save_feature_map(tensor, filename, cmap='jet'):
    aa = tensor[0].detach().cpu().numpy()
    aa_avg = np.mean(aa, axis=0)
    aa_avg = (aa_avg - aa_avg.min()) / (aa_avg.max() - aa_avg.min() + 1e-5)
    aa_avg = np.clip(aa_avg, 0, 1)

    # ---------- 新增 resize 到 1024x1024 ----------
    aa_resized = cv2.resize(aa_avg, (1024, 1024), interpolation=cv2.INTER_LINEAR)

    # ---------- 保存图像 ----------
    fig, ax = plt.subplots(figsize=(10.24, 10.24), dpi=100)  # 1024/100 = 10.24
    ax.imshow(aa_resized, cmap=cmap)
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    del fig, ax, aa, aa_avg, aa_resized
    gc.collect()

# ============== 加载模型 ==============
heads = {'hm': 1}
model = DLASeg(heads, final_kernel=1, head_conv=64)
state_dict = torch.load(model_weight_path, map_location='cpu')
model.load_state_dict(state_dict, strict=False)

model.eval().cuda()

# ============== 读取图像并构造输入 ==============
img = Image.open(image_path).convert('RGB')
img_tensor = transform(img).unsqueeze(0)  # [1, 3, H, W]
img_tensor = img_tensor.unsqueeze(2).repeat(1, 1, nframes, 1, 1).cuda()  # [1, 3, 5, H, W]

# ============== 前向传播 + 可视化 ==============
with torch.no_grad():
    feats = []
    for i in range(nframes):
        base_output = model.base(img_tensor[:, :, i, :, :])
        feats.append(base_output[0])

    x0 = img_tensor[:, :, 0, :, :]
    layersspatial = model.base(x0)
    layers2 = model.stdm(feats)
    layersspatial2 = model.dynamicFilter(x0)
    layers1 = model.dla_up(layersspatial)

    layers = []
    layers2 = list(layers2)

    for ii in range(3):
        l1 = layers1[ii].to('cuda')
        l2 = layers2[ii].to('cuda')
        ls2 = layersspatial2[ii].to('cuda')


        # 保存各类特征图
        save_feature_map(l1, f"{ii}_layers1.png",cmap='jet')
        save_feature_map(l2, f"{ii}_layers2.png",cmap='jet')
        save_feature_map(ls2, f"{ii}_layersspatial2.png")
        save_feature_map(l1 + l2, f"{ii}_layers1_layers2_sum.png",cmap='jet')
        save_feature_map(l1 + ls2, f"{ii}_layers1_layersspatial2_sum.png",cmap='jet')
        save_feature_map(l1 + l2 + ls2, f"{ii}_all_sum.png",cmap='jet')

        print(f"[INFO] 第 {ii} 组特征图保存完毕。")
        time.sleep(3)
