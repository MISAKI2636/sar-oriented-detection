# SAR 影像有向框检测

一张 800 × 400 的切片中，像素点 (200, 80) 应变成 (0.25, 0.20)。如果横纵坐标都除以宽度，纵坐标会缩小一半。这个仓库用可执行测试检查四个顶点的转换，同时保留去噪实验和训练配置。

项目来自团队算法竞赛。我测试了 YOLO11s，尝试迁移 SARATR-X。团队后续在外部平台采用 YOLO11m 路线。这里的 OBB 脚本来自另一组实验配置，不能据此复原决赛模型。

## 最小实验

从仓库根目录运行，建议使用独立的 Python 环境。本次在 Python 3.13.9 下验证，依赖版本范围见 [requirements.txt](requirements.txt)。

```bash
python -m pip install -r requirements.txt
python -B demo.py
```

示例在临时目录生成一张非正方形图片和一条 ship 标注，断言类别 ID 为 0，四个顶点与手算结果逐项一致。无需 GPU。此次已验证转换过程。

## 处理自己的切片

准备 `raw/train/images`、`raw/train/labels` 和对应的 `raw/val` 子目录。图片为小写扩展名的 png 或 jpg，标注为同名 txt，每行按顺序放四个顶点的八个像素坐标和类别。类别顺序为 ship、aircraft、car、tank、bridge、harbor。

```bash
python convert.py raw converted
```

[转换脚本](convert.py) 写出图像、归一化标签和 `converted/data.yaml`。请使用空输出目录。缺失标签或不匹配的类别可能被跳过，训练前应比较文件数并抽查框的顺序，按原始大图分组划分数据，避免相邻切片跨集合。

## 可选实验

- [去噪模块](sar_denoiser.py) 包括 Lee、Kuan 等滤波方法，独立于转换流程。
- [训练入口](train_obb.py) 依赖 Ultralytics 和本地可信 OBB 权重。先安装 [视觉依赖](requirements-vision.txt)，再运行 `python train_obb.py yolo11x-obb.pt converted/data.yaml`。当前配置指定 CUDA 设备 0、图像大小 640、批量 16、100 轮。实际模型规格取决于传入的权重。
- 当前验证环境缺少 OpenCV，未测试去噪，也未训练检测模型。仓库不含比赛图像、权重、Ultralytics 框架源码或 SARATR-X 实现。

[个人复盘](NOTES.md) 和 [合成示例](demo.py) 是整理时补写的材料。第三方依赖和外部数据各自适用原有许可与使用条款。
