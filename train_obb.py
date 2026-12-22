import argparse
from pathlib import Path
from ultralytics import YOLO
import os


def main():
    # 加载YOLOv11 OBB模型
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("yaml", type=Path)
    args = parser.parse_args()
    if not args.weights.is_file() or not args.yaml.is_file():
        parser.error("Supply local OBB weights and a dataset YAML file")
    model = YOLO(str(args.weights))

    # 训练配置
    model.train(
        data=str(args.yaml),
        epochs=100,
        imgsz=640,  # 建议使用更大的图像尺寸以获得更好的检测效果
        batch=16,
        name='yolov11x_obb_train',
        device=0,  # CUDA:0
        patience=10,  # 早停耐心值
        lr0=0.01,  # 初始学习率
        lrf=0.01,  # 最终学习率系数
        momentum=0.937,  # 动量
        weight_decay=0.0005,  # 权重衰减
        warmup_epochs=3.0,  # 热身epochs
        warmup_momentum=0.8,  # 热身动量
        box=7.5,  # 框损失权重
        cls=0.5,  # 分类损失权重
        dfl=1.5,  # DFL损失权重
        pose=12.0,  # OBB特定参数，姿态损失权重
        kobj=1.0,  # 关键点对象损失权重
        label_smoothing=0.0,  # 标签平滑
        nbs=64,  # 标称批量大小
        hsv_h=0.015,  # 图像HSV-Hue增强（分数）
        hsv_s=0.7,  # 图像HSV-Saturation增强（分数）
        hsv_v=0.4,  # 图像HSV-Value增强（分数）
        degrees=0.0,  # 图像旋转（+/- deg）
        translate=0.1,  # 图像平移（+/- 分数）
        scale=0.5,  # 图像缩放（+/- 增益）
        shear=0.0,  # 图像剪切（+/- deg）
        perspective=0.0,  # 图像透视（+/- 分数），范围0-0.001
        flipud=0.0,  # 图像上下翻转（概率）
        fliplr=0.5,  # 图像左右翻转（概率）
        mosaic=1.0,  # 马赛克增强（概率）
        mixup=0.0,  # 混合增强（概率）
        copy_paste=0.0,  # 复制粘贴增强（概率）
    )


if __name__ == '__main__':
    main()
