#!/usr/bin/env python3
"""
优化的YOLO训练脚本
解决训练曲线图片和权重文件生成问题
"""

import os
import sys
import time
from pathlib import Path
import yaml

def check_training_environment():
    """检查训练环境"""
    print("=== 检查训练环境 ===")
    
    # 检查必要的文件
    required_files = ['yolo11n.pt', 'data.yaml']
    for file in required_files:
        if not os.path.exists(file):
            print(f"❌ 缺少必要文件: {file}")
            return False
        print(f"✓ {file} 存在")
    
    # 检查数据目录
    data_config_path = "data.yaml"
    with open(data_config_path, 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)
    
    train_dir = data_config.get('train', '')
    val_dir = data_config.get('val', '')
    
    if train_dir and os.path.exists(train_dir):
        train_images = len(list(Path(train_dir).glob("*.png")))
        train_labels_dir = Path(train_dir).parent / "labels"
        train_labels = len(list(train_labels_dir.glob("*.txt"))) if train_labels_dir.exists() else 0
        print(f"✓ 训练数据: {train_images} 图像, {train_labels} 标签")
    else:
        print(f"❌ 训练目录不存在: {train_dir}")
        return False
    
    if val_dir and os.path.exists(val_dir):
        val_images = len(list(Path(val_dir).glob("*.png")))
        val_labels_dir = Path(val_dir).parent / "labels"
        val_labels = len(list(val_labels_dir.glob("*.txt"))) if val_labels_dir.exists() else 0
        print(f"✓ 验证数据: {val_images} 图像, {val_labels} 标签")
    else:
        print(f"❌ 验证目录不存在: {val_dir}")
        return False
    
    return True

def create_optimized_training_config():
    """创建优化的训练配置"""
    print("\n=== 创建优化的训练配置 ===")
    
    config = {
        'data': 'data.yaml',
        'epochs': 50,  # 减少epochs用于测试
        'imgsz': 256,
        'batch': 8,    # 减少batch size避免内存问题
        'name': f'train_optimized_{int(time.time())}',
        'device': 'cpu',  # 使用CPU避免GPU问题
        'workers': 4,     # 减少workers
        'patience': 10,   # 早停耐心
        'save_period': 5, # 每5个epoch保存一次
        'plots': True,    # 启用绘图
        'exist_ok': True, # 允许覆盖现有目录
        'verbose': True,  # 详细输出
        'lr0': 0.01,      # 学习率
        'lrf': 0.01,      # 最终学习率
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'auto_augment': 'randaugment',
        'erasing': 0.4,
        'amp': True,      # 自动混合精度
    }
    
    print("训练配置:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    return config

def run_training():
    """运行训练"""
    print("\n=== 开始训练 ===")
    
    try:
        from ultralytics import YOLO
        
        # 加载模型
        print("正在加载YOLO模型...")
        model = YOLO('yolo11n.pt')
        
        # 创建优化配置
        train_config = create_optimized_training_config()
        
        # 开始训练
        print("开始训练过程...")
        results = model.train(**train_config)
        
        print("\n✅ 训练完成！")
        return results
        
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        print("\n故障排除建议:")
        print("1. 检查CUDA是否可用 (torch.cuda.is_available())")
        print("2. 检查GPU内存是否足够")
        print("3. 检查数据路径是否正确")
        print("4. 尝试减少batch size或图像尺寸")
        return None

def verify_training_results(run_name):
    """验证训练结果"""
    print(f"\n=== 验证训练结果: {run_name} ===")
    
    results_dir = Path("runs/detect") / run_name
    if not results_dir.exists():
        print(f"❌ 训练结果目录不存在: {results_dir}")
        return False
    
    print(f"训练结果目录: {results_dir}")
    
    # 检查关键文件
    expected_files = {
        '权重文件': ['weights/best.pt', 'weights/last.pt'],
        '训练曲线': ['results.png', 'results.csv'],
        '评估图表': ['confusion_matrix.png', 'F1_curve.png', 'P_curve.png', 'R_curve.png'],
        '配置': ['args.yaml']
    }
    
    all_files_exist = True
    for category, files in expected_files.items():
        print(f"\n{category}:")
        for file in files:
            file_path = results_dir / file
            if file_path.exists():
                print(f"  ✓ {file}")
            else:
                print(f"  ❌ {file} - 缺失")
                all_files_exist = False
    
    # 检查weights目录内容
    weights_dir = results_dir / "weights"
    if weights_dir.exists():
        weight_files = list(weights_dir.glob("*.pt"))
        print(f"\n权重文件 ({len(weight_files)} 个):")
        for weight_file in weight_files:
            print(f"  ✓ {weight_file.name}")
    else:
        print("\n❌ weights目录不存在")
        all_files_exist = False
    
    return all_files_exist

def main():
    """主函数"""
    print("=== 优化的YOLO训练脚本 ===")
    
    # 检查环境
    if not check_training_environment():
        print("❌ 环境检查失败，无法继续训练")
        return False
    
    # 运行训练
    results = run_training()
    
    if results is not None:
        # 获取训练运行的名称
        train_config = create_optimized_training_config()
        run_name = train_config['name']
        
        # 验证结果
        success = verify_training_results(run_name)
        
        if success:
            print("\n🎉 训练成功完成！所有输出文件已生成。")
            return True
        else:
            print("\n⚠ 训练完成，但部分输出文件缺失。")
            return False
    else:
        print("\n❌ 训练失败。")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ 优化训练流程完成！")
        sys.exit(0)
    else:
        print("\n❌ 优化训练流程失败。")
        sys.exit(1)
