# SAR Object Detection and Oriented Bounding Box Conversion
For this team project on detecting objects in synthetic aperture radar (SAR) images, I tested YOLO11s and explored adapting SARATR-X to the task.
# SAR 图像目标检测与有向框转换

全球校园人工智能算法精英大赛团队项目。我测试了 YOLO11s，尝试迁移 SARATR-X。团队后续在外部平台使用 YOLO11m。这里整理的是本地保留的标注、去噪与训练实验，未收录外部平台最终模型或 SARATR-X 框架。

## 两条实验路线

**有向框检测**　[toyoloobb.py](toyoloobb.py) 读取 train 和 val 中的图片与标注，将四个顶点的像素坐标分别除以图像宽、高，写出 YOLO OBB 数据集和 data.yaml。六类目标依次为 ship、aircraft、car、tank、bridge、harbor。[验证集转换](convert_val_to_yolo_obb.py) 对应已使用 YOLO 格式的数据。[yoloobb.py](yoloobb.py) 按本地 YOLO11x-OBB 权重配置训练。

**去噪与普通检测**　[Pre](Pre) 保留独立的原始脚本。[sar_denoiser.py](Pre/sar_denoiser.py) 包含 Lee、Kuan 等滤波方法，[batch_denoise.py](Pre/batch_denoise.py) 处理一批图片，[sync_labels.py](Pre/sync_labels.py) 同步标签。另见 [训练脚本](Pre/MAIN.py) 与 [优化配置](Pre/denoise_config_optimized.yaml)。

## 使用条件

脚本沿用 Windows 的路径写法。公开副本去掉了机器盘符及本地目录前缀。使用前应核对图片、标签、输出位置及 [数据配置](Pre/data.yaml)。原转换程序可能覆盖同名输出，先在数据副本上操作。普通框和有向框标签不能混用。

依赖参见 [Pre/requirements.txt](Pre/requirements.txt)，另涉及 Ultralytics、Pillow 和 tqdm。原版 `yoloobb.py` 还导入了 mypy。训练需要自行准备可信权重、数据和相应 GPU 环境。这里不报告未核实的精度或融合收益。
