#!/usr/bin/env python3
"""
标签文件同步脚本
将原始训练数据的标签文件复制到去噪目录
"""

import os
import shutil
from pathlib import Path

def sync_labels_to_denoised():
    """同步标签文件到去噪目录"""
    
    # 路径配置
    original_train_dir = Path("train")
    denoised_train_dir = Path("denoised_train")
    
    # 创建去噪目录的labels文件夹
    denoised_labels_dir = denoised_train_dir / "labels"
    denoised_labels_dir.mkdir(exist_ok=True)
    
    print("=== 开始同步标签文件 ===")
    
    # 获取原始标签文件列表
    original_labels_dir = original_train_dir / "labels"
    if not original_labels_dir.exists():
        print(f"错误: 原始标签目录不存在: {original_labels_dir}")
        return False
    
    # 获取去噪图像文件列表（用于验证对应关系）
    denoised_images_dir = denoised_train_dir / "images"
    denoised_image_files = list(denoised_images_dir.glob("*.png"))
    print(f"去噪图像文件数量: {len(denoised_image_files)}")
    
    # 复制标签文件
    copied_count = 0
    missing_count = 0
    
    for image_file in denoised_image_files:
        # 获取对应的标签文件名
        label_filename = image_file.stem + ".txt"
        original_label_path = original_labels_dir / label_filename
        denoised_label_path = denoised_labels_dir / label_filename
        
        if original_label_path.exists():
            # 复制标签文件
            shutil.copy2(original_label_path, denoised_label_path)
            copied_count += 1
        else:
            print(f"警告: 标签文件不存在: {original_label_path}")
            missing_count += 1
    
    print(f"\n=== 同步完成 ===")
    print(f"成功复制标签文件: {copied_count}")
    print(f"缺失的标签文件: {missing_count}")
    
    # 验证同步结果
    denoised_label_files = list(denoised_labels_dir.glob("*.txt"))
    print(f"去噪目录标签文件数量: {len(denoised_label_files)}")
    
    # 检查标签文件与图像文件的对应关系
    image_stems = {f.stem for f in denoised_image_files}
    label_stems = {f.stem for f in denoised_label_files}
    
    missing_labels = image_stems - label_stems
    if missing_labels:
        print(f"警告: {len(missing_labels)} 个图像文件没有对应的标签文件")
        for stem in sorted(missing_labels)[:5]:  # 只显示前5个
            print(f"  - {stem}.png")
    
    return True

def validate_data_config():
    """验证数据配置文件"""
    print("\n=== 验证数据配置 ===")
    
    # 检查data.yaml文件
    data_yaml_path = Path("data.yaml")
    if data_yaml_path.exists():
        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            content = f.read()
            print("data.yaml 内容:")
            print(content)
    
    # 检查去噪目录结构
    denoised_train_dir = Path("denoised_train")
    if denoised_train_dir.exists():
        print(f"\n去噪目录结构:")
        for item in denoised_train_dir.iterdir():
            if item.is_dir():
                file_count = len(list(item.glob("*")))
                print(f"  {item.name}/ - {file_count} 个文件")
            else:
                print(f"  {item.name}")

if __name__ == "__main__":
    # 同步标签文件
    success = sync_labels_to_denoised()
    
    if success:
        # 验证数据配置
        validate_data_config()
        print("\n✅ 标签文件同步完成！现在可以正常训练YOLO模型。")
    else:
        print("\n❌ 标签文件同步失败，请检查错误信息。")
