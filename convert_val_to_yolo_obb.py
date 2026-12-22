import os
import yaml
from pathlib import Path
from PIL import Image
import shutil


def convert_yolo_to_yolo_obb(dota_root_path, output_path, subset='val'):
    """
    将已有的YOLO格式数据集转换为YOLO OBB格式（直接复制，因为格式相同）
    
    Args:
        dota_root_path: 原始数据集根路径
        output_path: 输出YOLO格式数据集路径
        subset: 数据集子集 ('train', 'val', 'test')
    """
    dota_path = Path(dota_root_path)
    output_path = Path(output_path)

    # 创建输出目录结构
    (output_path / 'images' / subset).mkdir(parents=True, exist_ok=True)
    (output_path / 'labels' / subset).mkdir(parents=True, exist_ok=True)

    # 处理指定子集
    images_dir = dota_path / 'images'
    labels_dir = dota_path / 'labels'

    image_files = list(images_dir.glob('*.png')) + list(images_dir.glob('*.jpg'))

    processed_count = 0
    for img_path in image_files:
        # 对应的标签文件
        label_path = labels_dir / f"{img_path.stem}.txt"

        if not label_path.exists():
            continue

        # 复制图像文件
        output_img_path = output_path / 'images' / subset / img_path.name
        shutil.copy2(img_path, output_img_path)

        # 复制标签文件（直接复制，因为已经是YOLO格式）
        output_label_path = output_path / 'labels' / subset / f"{img_path.stem}.txt"
        shutil.copy2(label_path, output_label_path)
        
        processed_count += 1

    print(f"转换完成 {subset} 集: {processed_count} 张图像")


def create_data_yaml(output_path, classes, has_val=False):
    """创建data.yaml配置文件"""
    data = {
        'path': str(output_path),
        'train': 'images/train',
        'val': 'images/val' if has_val else 'images/train',  # 如果有验证集，使用验证集，否则用训练集
        'names': {i: cls for i, cls in enumerate(classes)}
    }

    yaml_path = output_path / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    
    return yaml_path


if __name__ == "__main__":
    # 验证集路径
    val_path = r".\val"
    output_path = r".\yolo_obb_dataset"
    
    classes = ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']

    # 转换验证集（直接复制，因为已经是YOLO格式）
    print("开始转换验证集...")
    convert_yolo_to_yolo_obb(val_path, output_path, subset='val')

    # 更新配置文件，设置验证集路径
    print("更新配置文件...")
    yaml_path = create_data_yaml(Path(output_path), classes, has_val=True)

    print(f"验证集转换完成！数据集保存在: {output_path}")
    print(f"更新后的配置文件: {yaml_path}")
