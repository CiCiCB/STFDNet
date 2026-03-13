# The Spatio-Temporal and Frequency Domain Learning Framework for Moving Object Detection in Satellite Video.  


## 项目概述

 STFDNet 是一个面向卫星视频运动目标检测的模驱结合框架，通过联合建模时序运动信息、频域特征与渐进式多域特征融合，提高复杂背景下目标检测的准确性与鲁棒性。 

```

```

## 环境配置
* 可以参考 [CenterNet](https://github.com/xingyizhou/CenterNet) 的方式构建 **conda 环境**，但需要注意将 CenterNet 中使用的 **DCNv2** 替换为本项目所使用的版本。由于本代码在 **PyTorch 1.7** 环境下使用的是 **最新版本的 [DCNv2](https://github.com/CharlesShang/DCNv2)**，因此需要进行相应替换。

* 也可以直接按照 [CenterNet](https://github.com/xingyizhou/CenterNet) 的环境配置方法，安装 **Python 3.7、PyTorch 1.7 和 Torchvision 0.8.1**，即可运行本项目代码。

* 本项目使用的数据集可通过 **百度网盘** 下载：
   https://pan.baidu.com/s/1QuLXsZEUkZMoQ9JJW6Qz4w?pwd=4afk
   **提取码：4afk**。下载后请将数据集放置在项目的 **data 文件夹**中。

* 

  
## 使用

#### 1.训练.
```bash
python train.py --model_name DSFNet --gpus 0,1 --lr 1.25e-4 --lr_step 30,45 --num_epochs 55 --batch_size 4 --val_intervals 5  --test_large_size True --datasetname rsdata --data_dir  ./data/RsCarData/
```

#### 2. 测试.
```bash
python test.py --model_name DSFNet --gpus 0 --load_model ./checkpoints/DSFNet.pth --test_large_size True --datasetname rsdata --data_dir  ./data/RsCarData/ 
```

#### (Optional 1) 测试和可视化
```bash
python test.py --model_name DSFNet --gpus 0 --load_model ./checkpoints/DSFNet.pth --test_large_size True --show_results True --datasetname rsdata --data_dir  ./data/RsCarData/ 
```

#### (Optional 2) 测试和可视化跟踪结果
```bash
python testTracking.py --model_name DSFNet --gpus 0 --load_model ./checkpoints/DSFNet.pth --test_large_size True --save_track_results True --datasetname rsdata --data_dir  ./data/RsCarData/ 
```

## Update

