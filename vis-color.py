import numpy as np
import matplotlib.pyplot as plt


# 定义生成随机特征图的函数
def generate_feature_map(shape=(64, 64), gradient=False):
    """Generate a random feature map or a gradient feature map."""
    if gradient:  # 为特定的 F_fre 和 F_fre - F_spa 生成水平渐变
        y = np.linspace(0, 1, shape[0])
        feature_map = np.tile(y, (shape[1], 1)).T
        return feature_map
    else:
        return np.random.rand(*shape)  # 普通随机特征图


# 创建 3x5 的子图网格
fig, axes = plt.subplots(3, 5, figsize=(15, 9))

# 定义特征图类型和对应的颜色映射
feature_types = ['F_ms', 'F_spa', 'F_fre', 'F_fre - F_spa', 'F_gl']
colormaps = ['RdYlBu', 'coolwarm', 'hot', 'RdYlGn', 'YlGnBu']

# 生成并绘制特征图
for i in range(3):
    for j in range(5):
        # 处理特殊情况：底行第五列为 F_fuse
        if i == 2 and j == 4:
            feature_types[j] = 'F_fuse'
            colormaps[j] = 'jet'
        # 处理底行的 F_fre 和 F_fre - F_spa，使用水平渐变
        if i == 2 and (j == 2 or j == 3):
            feature_map = generate_feature_map(gradient=True)
        else:
            feature_map = generate_feature_map()

        # 使用 imshow 绘制特征图
        axes[i, j].imshow(feature_map, cmap=colormaps[j])
        axes[i, j].set_title(feature_types[j], fontsize=10, pad=5)
        axes[i, j].axis('off')  # 关闭坐标轴

# 添加整体标题
plt.suptitle("Fig. 8: Examining pan-sharpening through the visualization of features in dual domains",
             fontsize=12, y=1.02)

# 调整布局以防止重叠
plt.tight_layout()

# 显示图像
plt.show()