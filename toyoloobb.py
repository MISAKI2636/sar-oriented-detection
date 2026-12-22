import os
import yaml
from pathlib import Path
from PIL import Image
import shutil


def convert_dota_to_yolo_obb(dota_root_path, output_path, subset='train'):
    """
    将DOTA数据集转换为YOLO OBB格式

    Args:
        dota_root_path: DOTA数据集根路径
        output_path: 输出YOLO格式数据集路径
        subset: 数据集子集 ('train', 'val', 'test')
    """
    dota_path = Path(dota_root_path)
    output_path = Path(output_path)

    # 创建输出目录结构
    (output_path / 'images' / subset).mkdir(parents=True, exist_ok=True)
    (output_path / 'labels' / subset).mkdir(parents=True, exist_ok=True)

    # 类别映射
    classes = ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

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

        # 读取图像尺寸（需要安装PIL）
        with Image.open(img_path) as img:
            img_width, img_height = img.size

        # 复制图像文件
        output_img_path = output_path / 'images' / subset / img_path.name
        shutil.copy2(img_path, output_img_path)

        # 转换标签
        output_label_path = output_path / 'labels' / subset / f"{img_path.stem}.txt"

        with open(label_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        with open(output_label_path, 'w', encoding='utf-8') as f_out:
            for line in lines:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) < 9:
                    continue

                # 解析DOTA格式: x1 y1 x2 y2 x3 y3 x4 y4 classname difficulty
                try:
                    # 提取坐标（前8个值）
                    coords = list(map(float, parts[:8]))
                    class_name = parts[8]

                    if class_name not in class_to_idx:
                        continue

                    class_id = class_to_idx[class_name]

                    # 归一化坐标并进行裁剪
                    normalized_coords = []
                    for i in range(0, 8, 2):
                        x = coords[i] / img_width
                        y = coords[i + 1] / img_height

                        # 防止超出 [0, 1] 范围，裁剪坐标
                        x = min(max(x, 0.0), 1.0)
                        y = min(max(y, 0.0), 1.0)

                        normalized_coords.extend([x, y])

                    # 写入YOLO OBB格式: class_id x1 y1 x2 y2 x3 y3 x4 y4
                    line_out = f"{class_id} " + " ".join(f"{coord:.6f}" for coord in normalized_coords)
                    f_out.write(line_out + '\n')

                except (ValueError, IndexError) as e:
                    print(f"Error processing line in {label_path}: {line}, error: {e}")
                    continue
        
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
    dota_val_path = r".\val"
    dota_train_path = r".\train"

    output_path = r".\yolo_obb_dataset"
    
    classes = ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']

    # 转换验证集
    #train
    print("开始转换验证集...")
    convert_dota_to_yolo_obb(dota_train_path, output_path, subset='train')
    print("更新配置文件...")
    yaml_path = create_data_yaml(Path(output_path), classes, has_val=True)

    print(f"验证集转换完成！数据集保存在: {output_path}")

    #val
    print("开始转换验证集...")
    convert_dota_to_yolo_obb(dota_val_path, output_path, subset='val')
    print("更新配置文件...")
    yaml_path = create_data_yaml(Path(output_path), classes, has_val=True)

    print(f"验证集转换完成！数据集保存在: {output_path}")
