#!/usr/bin/env python3
"""
YOLO训练与SAR去噪模块集成示例
展示如何在YOLO训练流程中集成SAR图像去噪
"""

import os
import sys
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader
import cv2
import numpy as np
from sar_denoiser import SARDenoiser, DenoisingDataset
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class YOLODenoisingIntegration:
    """
    YOLO训练与SAR去噪集成类
    提供多种集成方式
    """
    
    def __init__(self, config_path: str = "denoise_config.yaml"):
        """
        初始化集成类
        
        Args:
            config_path: 参数配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.denoiser = None
        
    def _load_config(self) -> dict:
        """加载配置文件"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        return {}
    
    def initialize_denoiser(self, algorithm: str = None, device: str = None):
        """初始化去噪器"""
        if algorithm is None:
            algorithm = self.config.get('global', {}).get('default_algorithm', 'adaptive')
        
        if device is None:
            device = self.config.get('global', {}).get('device', 'auto')
        
        self.denoiser = SARDenoiser(
            algorithm=algorithm,
            device=device,
            config_path=self.config_path
        )
        logger.info(f"初始化去噪器 - 算法: {algorithm}, 设备: {self.denoiser.device}")
    
    def preprocess_dataset(self, input_dir: str, output_dir: str, file_pattern: str = "*.png"):
        """
        预处理整个数据集（预去噪模式）
        在训练前对数据集进行批量去噪
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            file_pattern: 文件匹配模式
        """
        if self.denoiser is None:
            self.initialize_denoiser()
        
        logger.info(f"开始预处理数据集: {input_dir} -> {output_dir}")
        self.denoiser.batch_denoise(input_dir, output_dir, file_pattern)
        logger.info("数据集预处理完成")
    
    def create_denoising_dataloader(self, original_dataset, batch_size: int = 16, 
                                  num_workers: int = 8, apply_denoising: bool = True):
        """
        创建集成去噪的数据加载器（实时去噪模式）
        在训练过程中实时应用去噪
        
        Args:
            original_dataset: 原始数据集
            batch_size: 批次大小
            num_workers: 工作进程数
            apply_denoising: 是否应用去噪
            
        Returns:
            集成去噪的数据加载器
        """
        if self.denoiser is None:
            self.initialize_denoiser()
        
        # 创建去噪数据集包装器
        denoising_dataset = DenoisingDataset(
            original_dataset=original_dataset,
            denoiser=self.denoiser,
            apply_denoising=apply_denoising
        )
        
        # 创建数据加载器
        dataloader = DataLoader(
            denoising_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            pin_memory=True
        )
        
        logger.info(f"创建去噪数据加载器 - 批次大小: {batch_size}, 工作进程: {num_workers}")
        return dataloader
    
    def integrate_with_yolo_training(self, train_dir: str, val_dir: str = None, 
                                   mode: str = "preprocess", algorithm: str = None):
        """
        与YOLO训练流程集成的主要函数
        
        Args:
            train_dir: 训练数据目录
            val_dir: 验证数据目录（可选）
            mode: 集成模式 ('preprocess', 'realtime')
            algorithm: 去噪算法
        """
        if self.denoiser is None:
            self.initialize_denoiser(algorithm)
        
        if mode == "preprocess":
            # 预去噪模式：在训练前处理所有数据
            train_output = Path(train_dir).parent / "denoised_train"
            self.preprocess_dataset(train_dir, str(train_output))
            
            if val_dir:
                val_output = Path(val_dir).parent / "denoised_val"
                self.preprocess_dataset(val_dir, str(val_output))
            
            logger.info("预去噪模式集成完成")
            logger.info(f"训练数据: {train_output}")
            if val_dir:
                logger.info(f"验证数据: {val_output}")
                
        elif mode == "realtime":
            # 实时去噪模式：在训练过程中应用去噪
            logger.info("实时去噪模式配置完成")
            logger.info("在创建数据加载器时使用 create_denoising_dataloader() 方法")
        
        else:
            raise ValueError(f"不支持的集成模式: {mode}")
    
    def compare_performance(self, original_images_dir: str, denoised_images_dir: str, 
                          sample_count: int = 10):
        """
        比较去噪前后的性能
        
        Args:
            original_images_dir: 原始图像目录
            denoised_images_dir: 去噪后图像目录
            sample_count: 采样数量
        """
        import matplotlib.pyplot as plt
        
        original_path = Path(original_images_dir)
        denoised_path = Path(denoised_images_dir)
        
        # 获取样本图像
        original_files = list(original_path.glob("*.png"))[:sample_count]
        denoised_files = list(denoised_path.glob("*.png"))[:sample_count]
        
        if not original_files or not denoised_files:
            logger.warning("没有找到足够的图像文件进行比较")
            return
        
        # 创建对比图
        fig, axes = plt.subplots(2, min(len(original_files), 5), figsize=(15, 6))
        if len(original_files) == 1:
            axes = axes.reshape(2, 1)
        
        for i, (orig_file, denoised_file) in enumerate(zip(original_files, denoised_files)):
            if i >= 5:  # 最多显示5个样本
                break
                
            # 读取图像
            orig_img = cv2.imread(str(orig_file), cv2.IMREAD_GRAYSCALE)
            denoised_img = cv2.imread(str(denoised_file), cv2.IMREAD_GRAYSCALE)
            
            # 显示原始图像
            axes[0, i].imshow(orig_img, cmap='gray')
            axes[0, i].set_title(f'原始图像 {i+1}')
            axes[0, i].axis('off')
            
            # 显示去噪图像
            axes[1, i].imshow(denoised_img, cmap='gray')
            axes[1, i].set_title(f'去噪图像 {i+1}')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.savefig('denoising_comparison.png', dpi=300, bbox_inches='tight')
        logger.info("性能对比图已保存为 'denoising_comparison.png'")


def example_usage():
    """使用示例"""
    print("=== SAR去噪模块与YOLO训练集成示例 ===")
    
    # 初始化集成类
    integration = YOLODenoisingIntegration()
    
    # 示例1: 预去噪模式
    print("\n1. 预去噪模式示例:")
    integration.integrate_with_yolo_training(
        train_dir="train/images",
        val_dir="val/images",
        mode="preprocess",
        algorithm="adaptive"
    )
    
    # 示例2: 实时去噪模式
    print("\n2. 实时去噪模式示例:")
    
    # 假设我们有一个YOLO数据集类
    class MockYOLODataset:
        def __init__(self, image_dir):
            self.image_files = list(Path(image_dir).glob("*.png"))
        
        def __len__(self):
            return len(self.image_files)
        
        def __getitem__(self, idx):
            # 模拟YOLO数据加载
            img_path = self.image_files[idx]
            image = cv2.imread(str(img_path))
            # 返回图像和标签（这里简化）
            return image, 0
    
    # 创建模拟数据集
    train_dataset = MockYOLODataset("train/images")
    
    # 创建集成去噪的数据加载器
    dataloader = integration.create_denoising_dataloader(
        original_dataset=train_dataset,
        batch_size=16,
        num_workers=8,
        apply_denoising=True
    )
    
    print("实时去噪数据加载器创建成功")
    
    # 示例3: 批量处理
    print("\n3. 批量处理示例:")
    integration.preprocess_dataset(
        input_dir="train/images",
        output_dir="train/denoised_batch",
        file_pattern="*.png"
    )
    
    # 示例4: 性能对比
    print("\n4. 性能对比示例:")
    integration.compare_performance(
        original_images_dir="train/images",
        denoised_images_dir="train/denoised",
        sample_count=5
    )
    
    print("\n=== 示例完成 ===")


def integration_with_existing_yolo():
    """
    与现有YOLO代码集成的示例
    假设用户已经有YOLO训练代码
    """
    
    # 方式1: 在数据加载前预处理
    def preprocess_before_training():
        """训练前预处理数据"""
        integration = YOLODenoisingIntegration()
        integration.preprocess_dataset("train/images", "train/denoised")
        integration.preprocess_dataset("val/images", "val/denoised")
        
        # 然后使用去噪后的数据训练YOLO
        # 修改data.yaml中的路径指向去噪后的目录
    
    # 方式2: 在数据加载器中集成
    def integrate_in_dataloader(original_dataloader):
        """在数据加载器中集成去噪"""
        integration = YOLODenoisingIntegration()
        
        # 获取原始数据集
        original_dataset = original_dataloader.dataset
        
        # 创建去噪数据加载器
        denoising_dataloader = integration.create_denoising_dataloader(
            original_dataset=original_dataset,
            batch_size=original_dataloader.batch_size,
            num_workers=original_dataloader.num_workers
        )
        
        return denoising_dataloader
    
    # 方式3: 作为数据增强的一部分
    def as_data_augmentation():
        """作为数据增强使用"""
        integration = YOLODenoisingIntegration()
        integration.initialize_denoiser(algorithm="lee")
        
        # 创建去噪变换
        denoising_transform = create_denoising_transform(integration.denoiser)
        
        # 在数据增强流水线中使用
        # transforms.Compose([
        #     denoising_transform,
        #     # 其他增强...
        # ])


if __name__ == "__main__":
    example_usage()
