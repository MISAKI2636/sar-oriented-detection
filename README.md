# SAR 有向目标检测 · 四顶点标注转换与 YOLO 训练

**中文摘要**　面向合成孔径雷达（SAR）图像中的六类目标，将 DOTA 风格四顶点标注转换为 YOLO 有向框（OBB）格式。转换保留目标朝向，另有水平框检测和图像去噪流程。

**Abstract**　This project converts four-corner annotations for six classes of synthetic aperture radar targets into YOLO oriented bounding boxes. It preserves vertex order and object orientation. A separate pipeline supports image filtering and axis-aligned detection.

**个人工作**　全球校园人工智能算法精英大赛团队项目。我测试了 YOLO11s，并尝试将 [SARATR-X](https://github.com/MISAKI2636/saratrx-reproduction) 迁移到比赛数据。团队最终使用的 YOLO11m 在外部平台训练。本仓库保留标注转换、滤波和本地训练脚本。

[标注转换](toyoloobb.py) · [有向框训练](yoloobb.py) · [去噪模块](Pre/sar_denoiser.py) · [水平框转换](Pre/convert_dota_to_yolo.py)

## 实验结果 · 合成标注转换验证

![同一合成目标的水平框面积为 2,000 平方像素，四顶点有向框面积为 1,000 平方像素。](docs/figures/obb-conversion.png)

在这条合成样例中，水平外接框覆盖 **2,000 平方像素**，四顶点有向框覆盖 **1,000 平方像素**。将转换结果乘回原图宽高，四个顶点均与输入一致。面积差反映这条标注的几何形状，不能用来推断检测精度的变化。

以一张 **200 × 100** 像素的合成图像为例。四个顶点依次为 (20, 20)、(60, 40)、(50, 60)、(10, 40)。[转换函数](toyoloobb.py#L62-L93)将横坐标除以宽度、纵坐标除以高度，保留顶点顺序，输出类别编号和 8 个归一化坐标。

| 格式 | 标签内容 |
|---|---|
| DOTA 风格输入 | `20 20 60 40 50 60 10 40 ship 0` |
| YOLO OBB 输出 | `0 0.100000 0.200000 0.300000 0.400000 0.250000 0.600000 0.050000 0.400000` |

类别编号 0–5 依次对应 `ship`、`aircraft`、`car`、`tank`、`bridge` 和 `harbor`。转换器会跳过缺少同名标签的图片及未知类别记录，并把越界坐标裁剪到 [0, 1]。转换后需对比各类别的目标数，检查裁剪是否造成顶点重合。

<details>
<summary>用 Python 在临时目录验证示例，无需比赛数据或 GPU</summary>

在仓库根目录运行，依赖 Pillow 和 PyYAML。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from toyoloobb import convert_dota_to_yolo_obb

with TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "images").mkdir()
    (root / "labels").mkdir()
    Image.new("L", (200, 100)).save(root / "images/demo.png")
    (root / "labels/demo.txt").write_text(
        "20 20 60 40 50 60 10 40 ship 0", encoding="utf-8"
    )
    convert_dota_to_yolo_obb(root, root / "out", subset="val")
    label = (root / "out/labels/val/demo.txt").read_text(encoding="utf-8").strip()
    assert label == "0 0.100000 0.200000 0.300000 0.400000 0.250000 0.600000 0.050000 0.400000"
    print(label)
```

</details>

## 技术方案 · 有向框与水平框检测

| 环节 | 有向框检测 | 水平框检测 |
|---|---|---|
| 标注 | [toyoloobb.py](toyoloobb.py) 保留四个顶点，分别处理训练集和验证集 | [convert_dota_to_yolo.py](Pre/convert_dota_to_yolo.py) 取外接矩形，输出中心点和宽高 |
| 数据准备 | [验证集整理脚本](convert_val_to_yolo_obb.py)复制已经转换好的标签 | [批量去噪](Pre/batch_denoise.py)与[标签同步](Pre/sync_labels.py)分别执行 |
| 本地训练入口 | [yoloobb.py](yoloobb.py) 加载 YOLO11x-OBB | [Pre/MAIN.py](Pre/MAIN.py) 加载 YOLO11n |

[滤波模块](Pre/sar_denoiser.py#L142-L199)实现了 Lee 和 Kuan 等方法，[配置文件](Pre/denoise_config_optimized.yaml)保留参数设置。两条流程的标签格式和数据划分有差异。公开材料缺少同一验证集上的精度对照，无法据此量化去噪对检测性能的影响。

## 代码结构

| 路径 | 职责 |
|---|---|
| [toyoloobb.py](toyoloobb.py) · [convert_val_to_yolo_obb.py](convert_val_to_yolo_obb.py) | 转换四顶点坐标、整理验证集、生成数据配置 |
| [yoloobb.py](yoloobb.py) · [Pre/MAIN.py](Pre/MAIN.py) | 有向框与水平框模型的本地训练入口 |
| [Pre/sar_denoiser.py](Pre/sar_denoiser.py) · [Pre/batch_denoise.py](Pre/batch_denoise.py) | 单图滤波和批量处理 |
| [Pre/sync_labels.py](Pre/sync_labels.py) · [Pre/data.yaml](Pre/data.yaml) | 图像与标注配对、类别和目录配置 |

## 技术栈

Python、Pillow 和 PyYAML 用于标注转换与配置生成。NumPy、SciPy 和 OpenCV 用于图像处理。训练使用 PyTorch、Ultralytics YOLO11 和 CUDA。

## 数据与运行环境

- 有向框入口默认读取 `train/images`、`train/labels`、`val/images` 和 `val/labels`，同名图片和标签配对。输出写入 `yolo_obb_dataset`，并生成 `data.yaml`。
- 原脚本使用 Windows 路径，可能覆盖同名输出。运行前请在数据副本中核对路径、类别顺序和[水平框数据配置](Pre/data.yaml)。
- 预处理依赖见 [Pre/requirements.txt](Pre/requirements.txt)。训练还涉及 Ultralytics、Pillow、tqdm 和相应 GPU 环境。原版 `yoloobb.py` 导入了 mypy。比赛数据和权重需另行准备。
