#!/usr/bin/env python3
"""
优化去噪执行脚本
使用优化参数对训练图像进行去噪处理
"""

import os
import sys
import time
from datetime import datetime
import subprocess

def check_dependencies():
    """检查依赖包是否已安装"""
    required_packages = ["cv2", "scipy", "matplotlib"]
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == "cv2":
                import cv2
            elif package == "scipy":
                import scipy
            elif package == "matplotlib":
                import matplotlib
            print(f"✓ {package} 已安装")
        except ImportError:
            missing_packages.append(package)
            print(f"✗ {package} 未安装")
    
    return len(missing_packages) == 0, missing_packages

def execute_optimized_denoising():
    """执行优化去噪处理"""
    print("=" * 60)
    print("优化去噪处理执行系统")
    print("=" * 60)
    
    # 检查依赖包
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 检查依赖包状态...")
    deps_ok, missing = check_dependencies()
    
    if not deps_ok:
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 依赖包不完整，缺失: {', '.join(missing)}")
        print("请先运行: python monitor_dependencies.py")
        return False
    
    # 检查输入目录
    input_dir = "train/images"
    if not os.path.exists(input_dir):
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 错误: 输入目录不存在: {input_dir}")
        return False
    
    # 创建输出目录
    output_dir = "train/denoised_optimized"
    os.makedirs(output_dir, exist_ok=True)
    
    # 执行去噪处理
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 开始执行优化去噪处理...")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"配置文件: denoise_config_optimized.yaml")
    
    try:
        # 使用批处理去噪脚本
        cmd = [
            sys.executable, "batch_denoise.py",
            "--input", input_dir,
            "--output", output_dir,
            "--algorithm", "adaptive",
            "--config", "denoise_config_optimized.yaml",
            "--overwrite"
        ]
        
        print(f"\n执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        
        if result.returncode == 0:
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 优化去噪处理完成！")
            print(f"输出文件数量: {len(os.listdir(output_dir))}")
            return True
        else:
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 去噪处理失败:")
            print(f"错误输出: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 去噪处理超时")
        return False
    except Exception as e:
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 去噪处理异常: {str(e)}")
        return False

def update_dataset_config():
    """更新数据集配置指向优化后的图像"""
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 更新数据集配置...")
    
    try:
        # 读取当前data.yaml
        with open("data.yaml", "r", encoding="utf-8") as f:
            content = f.read()
        
        # 更新训练路径指向优化后的图像
        updated_content = content.replace("train: train/images", "train: train/denoised_optimized")
        
        # 写入更新后的配置
        with open("data_optimized.yaml", "w", encoding="utf-8") as f:
            f.write(updated_content)
        
        print("✓ 已创建优化数据集配置: data_optimized.yaml")
        return True
        
    except Exception as e:
        print(f"✗ 更新数据集配置失败: {str(e)}")
        return False

def main():
    """主执行函数"""
    print("优化去噪处理执行计划")
    print("=" * 40)
    print("1. 检查依赖包状态")
    print("2. 执行优化去噪处理")
    print("3. 更新数据集配置")
    print("4. 准备对比训练")
    print("=" * 40)
    
    # 步骤1: 检查依赖包
    if not check_dependencies()[0]:
        print("\n请先安装依赖包: python monitor_dependencies.py")
        return False
    
    # 步骤2: 执行优化去噪
    if not execute_optimized_denoising():
        return False
    
    # 步骤3: 更新数据集配置
    if not update_dataset_config():
        return False
    
    # 完成
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 优化去噪处理全部完成！")
    print("\n下一步操作:")
    print("1. 运行对比训练: python run_training.py --data data_optimized.yaml")
    print("2. 分析性能改进效果")
    print("3. 根据结果进一步微调参数")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
