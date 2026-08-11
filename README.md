# YOLOv8 A & B TEAM Detection

基于 YOLOv8 的目标检测模型，适用于 cs2。训练好的 best.pt 放在 weights 文件夹，results.csv 等文件放在 docs 等文件夹。实现了可视化，可以读取一段视频，并实时分析画面中的人物阵营，见"快速开始"启动。

##  项目亮点

- ✅ 测试集 mAP50 达到 0.918，泛化能力强
- ✅ 提供开箱即用的视频实时检测工具
- ✅ 完整训练/验证/测试流程可复现

##  性能指标

| 数据集 | 图片数 | 实例数 | mAP50 | mAP50-95 | Precision | Recall |
|--------|--------|--------|-------|----------|-----------|--------|
| Train  | 5,422  | -      | -     | -        | -         | -      |
| Val    | 1,425  | 1,907  | 0.934 | 0.655    | 0.940     | 0.877  |
| **Test**   | **553**    | **768**    | **0.918** | **0.635**    | **0.908**     | **0.863**  |

>  测试集与验证集指标接近，表明模型未过拟合，具备良好的泛化能力。

##  数据集说明

| 划分 | 图片数量 | 用途 |
|------|----------|------|
| Train | 5,422 | 模型训练 |
| Val | 1,425 | 训练过程中验证与超参调整 |
| Test | 553 | 最终独立评估（不参与训练） |

- **类别**: `A`, `B`
- **标注格式**: YOLO TXT (归一化 xywh)
- **数据集配置**: 见 `data/data.yaml`

##  快速开始

### 1. 安装依赖

确保已安装 Python 3.9+，然后安装项目依赖：

```bash
pip install -r requirements.txt
```

**环境依赖说明：**

| 依赖类别 | 关键包 | 用途说明 |
|---------|--------|---------|
| 深度学习框架 | `torch`, `torchvision` | PyTorch 深度学习引擎（建议按 CUDA 版本手动安装） |
| YOLOv8 框架 | `ultralytics` | YOLOv8 模型训练与推理核心库 |
| 图像处理 | `opencv-python`, `Pillow` | 视频读取、图像预处理与 GUI 渲染 |
| 数值计算 | `numpy`, `scipy` | 矩阵运算与科学计算 |
| 可视化 | `matplotlib`, `seaborn` | 训练曲线、混淆矩阵等可视化图表 |
| 工具库 | `tqdm`, `requests` | 进度条显示与网络请求（自动下载预训练权重） |

>  **GPU 加速建议**：若使用 NVIDIA GPU，请先安装对应 CUDA 版本的 PyTorch：
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
> ```

### 2. 训练模型

```bash
python train.py --model yolov8n.pt --epochs 100 --imgsz 640 --batch 16
```

常用参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `yolov8n.pt` | 预训练模型名称或本地权重路径 |
| `--epochs` | `100` | 训练轮数 |
| `--imgsz` | `640` | 输入图像尺寸 |
| `--batch` | `16` | 批次大小，设为 -1 则自动计算 |
| `--device` | `0` | GPU 设备号，如 '0' 或 'cpu' |
| `--workers` | `8` | 数据加载线程数 |
| `--resume` | `False` | 从上次中断的训练继续 |

### 3. 视频实时检测

```bash
python video_detector.py
```

启动后点击"选择视频"按钮加载视频文件，即可实时查看人物阵营检测结果。支持暂停、继续和停止操作。

##  项目结构

```
.
── train.py              # 训练脚本
── video_detector.py     # 视频实时检测 GUI
── requirements.txt      # 环境依赖
── README.md             # 项目说明
── data/                 # 数据集配置
│   ── data.yaml
── weights/              # 模型权重
│   ── best.pt
── runs/                 # 训练输出（自动创建）
│   ── detect/
── docs/                 # 结果文件
    ── results.csv
