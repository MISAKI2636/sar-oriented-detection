#!/usr/bin/env python3
"""
YOLO训练脚本 - 使用yolov11环境
"""

import sys
import os

def main():
    print("=== YOLO训练脚本 ===")
    
    # 检查必要的文件
    required_files = ['yolo11n.pt', 'data.yaml']
    for file in required_files:
        if not os.path.exists(file):
            print(f"错误: 缺少必要文件 {file}")
            return False
    
    print("✓ 所有必要文件都存在")
    
    try:
        from ultralytics import YOLO
        
        print("正在加载YOLO模型...")
        model = YOLO('yolo11n.pt')
        
        # 检查GPU支持
        import torch
        print("开始训练...")
        model.train(
            data='data.yaml',
            epochs=100,
            imgsz=256,
            batch=16,
            name='train3',
            device='GPU'
        )
        
        print("训练完成！")
        return True
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        print("\n故障排除建议:")
        print("1. 检查data.yaml文件格式")
        print("2. 确保训练数据目录存在")
        print("3. 检查GPU内存是否足够")
        return False

if __name__ == '__main__':
    success = main()
    if success:
        print("训练成功完成！")
    else:
        print("训练失败，请检查上述错误信息")
        sys.exit(1)
