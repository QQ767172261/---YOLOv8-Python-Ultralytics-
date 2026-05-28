石榴病害数据集 -该数据集包含 473 张带注释的番石榴图像，分为三类。图像经过了反锐化掩模和 CLAHE 等预处理步骤。预处理后的图像数量增加到 3,784 张图像数据。这三类是：
1.炭疽病
2.果蝇
3.健康水果

图像是在 7 月果实成熟季节从孟加拉国拉贾沙希和帕布纳的番石榴园收集的，此时正值疾病最易发季节。植物病理学家验证了图像的分类准确性。每张图像都经过预处理，大小一致，为 512 x 512 像素，采用 RGB 格式，适合深度学习和图像处理应用。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d4fe673ac4c146e2bda9b626d576f021.png)


单张图片细节
尺寸：512 x 512像素
色彩模式：RGB
格式：PNG
文件大小：300–500 KB

用途和应用
该数据集非常适合训练和测试机器学习模型，其目标是：
自动疾病检测：能够快速准确地检测常见的番石榴疾病。
图像分类：对农业应用中的监督学习很有用。
计算机视觉研究：支持使用图像处理进行植物病理学研究。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1f1dafc6c6424a48abd185905e8d56b3.png)
当YOLOv8训练关键代码，包括数据集准备、模型加载、训练配置和训练过程。我们将使用Python和Ultralytics库来实现这些步骤。

### 1. 数据集准备

#### 数据集概述
- **数据集名称**: 番石榴病虫害检测数据集
- **数据集来源**: 孟加拉国拉贾沙希和帕布纳的番石榴园
- **数据集内容**: 包含3,784张预处理后的图像，每张图像都有对应的标签文件，标签文件采用YOLO格式。
- **检测目标**: 3类检测目标，包括'炭疽病', '果蝇', '健康水果'。
- **图像尺寸**: 512 x 512像素
- **色彩模式**: RGB
- **格式**: PNG
- **文件大小**: 300–500 KB

#### 数据集目录结构
```
Guava-Dataset/
├── images/
│   ├── train/
│   │   ├── image1.png
│   │   ├── image2.png
│   │   └── ...
│   └── val/
│       ├── image1.png
│       ├── image2.png
│       └── ...
└── labels/
    ├── train/
    │   ├── image1.txt
    │   ├── image2.txt
    │   └── ...
    └── val/
        ├── image1.txt
        ├── image2.txt
        └── ...
```

### 2. 数据集配置文件 (`data.yaml`)

创建一个`data.yaml`文件，配置数据集路径和类别信息。

```yaml
# data.yaml
train: Guava-Dataset/images/train
val: Guava-Dataset/images/val

nc: 3  # 类别数量
names: ['炭疽病', '果蝇', '健康水果']  # 类别名称
```

### 3. 训练脚本 (`train_yolov8.py`)

创建一个训练脚本`train_yolov8.py`，包含数据集加载、模型加载、训练配置和训练过程。

```python
# train_yolov8.py
import torch
from ultralytics import YOLO

def train_model(data_yaml_path, model_config, epochs, batch_size, img_size, device):
    # 选择设备
    device = torch.device(device)

    # 加载预训练的YOLOv8模型
    model = YOLO(model_config)

    # 设置数据集路径
    data_path = data_yaml_path

    # 开始训练
    results = model.train(
        data=data_path,
        epochs=epochs,  # 训练周期数
        batch=batch_size,  # 每批样本数量
        imgsz=img_size,  # 输入图像尺寸
        name="yolov8_guava",  # 输出模型的名字
        patience=10,  # 提早停止的耐心参数
        workers=4,  # 工作线程数
        device=device  # 设备（CPU或GPU）
    )

    # 保存训练完成的模型
    model.export(format="onnx")

if __name__ == "__main__":
    data_yaml_path = 'data.yaml'
    model_config = 'yolov8n.pt'  # 你可以选择其他预训练模型，如'yolov8s.pt', 'yolov8m.pt'等
    epochs = 100
    batch_size = 16
    img_size = 512
    device = '0'  # 使用GPU，如果需要使用CPU，可以改为'cpu'

    train_model(data_yaml_path, model_config, epochs, batch_size, img_size, device)
```

### 4. 详细解释

#### 数据集配置文件 (`data.yaml`)
- **`train`**: 训练集图像路径。
- **`val`**: 验证集图像路径。
- **`nc`**: 类别数量。
- **`names`**: 类别名称列表。

#### 训练脚本 (`train_yolov8.py`)
- **`train_model`**: 主训练函数。
  - **`data_yaml_path`**: 数据集配置文件路径。
  - **`model_config`**: 预训练模型路径。
  - **`epochs`**: 训练周期数。
  - **`batch_size`**: 每批样本数量。
  - **`img_size`**: 输入图像尺寸。
  - **`device`**: 训练设备（CPU或GPU）。
- **`torch.device(device)`**: 选择训练设备。
- **`YOLO(model_config)`**: 加载预训练的YOLOv8模型。
- **`model.train`**: 开始训练过程，传入训练配置参数。
- **`model.export`**: 导出训练完成的模型为ONNX格式。

### 5. 运行训练脚本

确保你的数据集路径和类别信息正确无误后，运行训练脚本：

```bash
python train_yolov8.py
```

### 6. 注意事项

1. **数据集路径**：确保数据集路径正确，特别是`data.yaml`文件中的路径。
2. **模型配置**：确保模型配置文件路径正确。
3. **图像大小**：`img_size`应与数据集中的图像尺寸一致，这里设置为512。
4. **设备**：确保设备（CPU或GPU）可用。
5. **超参数调整**：根据实际情况调整训练参数，如学习率、批量大小等，以获得最佳训练效果。

### 7. 总结

通过以上步骤，你可以使用YOLOv8训练一个针对番石榴病虫害检测的目标检测模型。希望这些信息对你有帮助！我。
