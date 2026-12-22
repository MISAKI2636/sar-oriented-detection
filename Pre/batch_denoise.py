#!/usr/bin/env python3
"""
SAR图像批量去噪脚本
支持命令行参数，可集成到YOLO数据预处理流程
"""

import argparse
import os
import sys
from pathlib import Path
import yaml
from sar_denoiser import SARDenoiser
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='SAR图像批量去噪工具')
    
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='输入图像目录路径')
    parser.add_argument('--output', '-o', type=str, required=True,
                       help='输出图像目录路径')
    parser.add_argument('--algorithm', '-a', type=str, default='adaptive',
                       choices=['lee', 'kuan', 'bm3d', 'nlm', 'adaptive'],
                       help='去噪算法 (默认: adaptive)')
    parser.add_argument('--config', '-c', type=str, default='denoise_config.yaml',
                       help='参数配置文件路径 (默认: denoise_config.yaml)')
    parser.add_argument('--pattern', '-p', type=str, default='*.png',
                       help='文件匹配模式 (默认: *.png)')
    parser.add_argument('--device', '-d', type=str, default='auto',
                       choices=['cpu', 'cuda', 'auto'],
                       help='计算设备 (默认: auto)')
    parser.add_argument('--overwrite', action='store_true',
                       help='覆盖已存在的输出文件')
    parser.add_argument('--target-class', type=str, default=None,
                       choices=['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor'],
                       help='目标类别，用于加载优化参数')
    
    return parser.parse_args()

def load_target_specific_config(config_path: str, target_class: str = None) -> dict:
    """加载针对特定目标类别的优化配置"""
    if not os.path.exists(config_path):
        logger.warning(f"配置文件 {config_path} 不存在，使用默认参数")
        return {}
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        if target_class and 'target_specific' in config:
            target_config = config['target_specific'].get(target_class, {})
            if target_config:
                logger.info(f"加载 {target_class} 类别的优化参数")
                return target_config
            else:
                logger.warning(f"未找到 {target_class} 类别的优化参数，使用默认参数")
        
        return {}
    except Exception as e:
        logger.error(f"加载配置文件失败: {e}")
        return {}

def main():
    """主函数"""
    args = parse_arguments()
    
    # 验证输入目录
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"输入目录不存在: {args.input}")
        sys.exit(1)
    
    # 创建输出目录
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 加载目标特定配置
    target_config = load_target_specific_config(args.config, args.target_class)
    
    # 初始化去噪器
    try:
        denoiser = SARDenoiser(
            algorithm=args.algorithm,
            device=args.device,
            config_path=args.config if os.path.exists(args.config) else None
        )
    except Exception as e:
        logger.error(f"初始化去噪器失败: {e}")
        sys.exit(1)
    
    # 获取图像文件列表
    image_files = list(input_path.glob(args.pattern))
    if not image_files:
        logger.warning(f"在 {args.input} 中未找到匹配 {args.pattern} 的图像文件")
        sys.exit(1)
    
    logger.info(f"找到 {len(image_files)} 个图像文件，开始批量去噪...")
    logger.info(f"算法: {args.algorithm}, 设备: {denoiser.device}")
    
    # 处理图像
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    for i, img_file in enumerate(image_files):
        output_file = output_path / img_file.name
        
        # 检查是否跳过已存在的文件
        if output_file.exists() and not args.overwrite:
            logger.debug(f"跳过已存在的文件: {output_file}")
            skipped_count += 1
            continue
        
        try:
            # 应用目标特定参数
            denoise_kwargs = {}
            if target_config and 'parameters' in target_config:
                denoise_kwargs.update(target_config['parameters'])
            
            # 执行去噪
            denoised = denoiser.denoise(str(img_file), **denoise_kwargs)
            
            # 保存结果
            cv2.imwrite(str(output_file), denoised)
            processed_count += 1
            
            if (i + 1) % 10 == 0:
                logger.info(f"进度: {i + 1}/{len(image_files)}")
                
        except Exception as e:
            logger.error(f"处理 {img_file} 时出错: {e}")
            error_count += 1
    
    # 输出统计信息
    logger.info("批量去噪完成!")
    logger.info(f"处理统计: 成功 {processed_count}, 跳过 {skipped_count}, 失败 {error_count}")
    logger.info(f"输出目录: {output_path}")

def batch_denoise_dataset():
    """
    批量处理YOLO数据集的便捷函数
    可以直接在Python代码中调用
    """
    # 从配置文件读取默认路径
    config_path = 'denoise_config.yaml'
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        batch_config = config.get('batch_processing', {})
        input_dir = batch_config.get('input_directory', 'train/images')
        output_dir = batch_config.get('output_directory', 'train/denoised')
        file_pattern = batch_config.get('file_pattern', '*.png')
        
        # 执行批量处理
        denoiser = SARDenoiser(config_path=config_path)
        denoiser.batch_denoise(input_dir, output_dir, file_pattern)
    else:
        logger.error("配置文件不存在，无法执行批量处理")

if __name__ == "__main__":
    # 导入cv2（在函数内部导入以避免命令行使用时的问题）
    import cv2
    main()
