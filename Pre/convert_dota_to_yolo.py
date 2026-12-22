import os
import shutil
import random
import cv2
from tqdm import tqdm  # 导入进度条库

# 参数设置
classes = ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']
class_to_id = {cls: idx for idx, cls in enumerate(classes)}

dota_ann_dir = r".\train\annfiles"
dota_img_dir = r".\train\images"

output_dir = r".\yolo_dataset"
train_ratio = 0.8  # 80%训练，20%验证

# 创建YOLO目录结构
for subfolder in ['train/images', 'train/labels', 'val/images', 'val/labels']:
    os.makedirs(os.path.join(output_dir, subfolder), exist_ok=True)

# 读取所有文件名
ann_files = sorted([f for f in os.listdir(dota_ann_dir) if f.endswith('.txt')])
random.shuffle(ann_files)
split_index = int(len(ann_files) * train_ratio)

train_files = ann_files[:split_index]
val_files = ann_files[split_index:]


def convert_polygon_to_yolo_bbox(points, img_w, img_h):
    xs = [points[i] for i in range(0, 8, 2)]
    ys = [points[i] for i in range(1, 8, 2)]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    x_center = (xmin + xmax) / 2 / img_w
    y_center = (ymin + ymax) / 2 / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return x_center, y_center, width, height


def process_file(filename, is_train=True):
    base_name = os.path.splitext(filename)[0]
    ann_path = os.path.join(dota_ann_dir, filename)
    img_path = os.path.join(dota_img_dir, base_name + '.png')  # 图片后缀为 .png？

    if not os.path.exists(img_path):
        img_path = os.path.join(dota_img_dir, base_name + '.jpg')  # 备用

    if not os.path.exists(img_path):
        print(f"[警告] 找不到图像: {base_name}")
        return

    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # 目标 YOLO 文件路径
    yolo_label_path = os.path.join(
        output_dir,
        'train/labels' if is_train else 'val/labels',
        base_name + '.txt'
    )
    yolo_img_path = os.path.join(
        output_dir,
        'train/images' if is_train else 'val/images',
        base_name + os.path.splitext(img_path)[-1]
    )

    with open(ann_path, 'r') as f_in, open(yolo_label_path, 'w') as f_out:
        for line in f_in:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            coords = list(map(float, parts[:8]))
            class_name = parts[8]
            if class_name not in class_to_id:
                continue

            cls_id = class_to_id[class_name]
            x_center, y_center, width, height = convert_polygon_to_yolo_bbox(coords, w, h)
            x_center = min(max(x_center, 0), 1)
            y_center = min(max(y_center, 0), 1)
            width = min(max(width, 0), 1)
            height = min(max(height, 0), 1)

            f_out.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

    shutil.copy(img_path, yolo_img_path)


# 处理训练集并添加进度条
for f in tqdm(train_files, desc="Processing train files", unit="file"):
    process_file(f, is_train=True)

# 处理验证集并添加进度条
for f in tqdm(val_files, desc="Processing validation files", unit="file"):
    process_file(f, is_train=False)

# 生成 data.yaml
yaml_path = os.path.join(output_dir, 'data.yaml')
with open(yaml_path, 'w') as f:
    f.write(f"train: {output_dir}/train/images\n")
    f.write(f"val: {output_dir}/val/images\n")
    f.write(f"nc: {len(classes)}\n")
    f.write(f"names: {classes}\n")

print("✅ 转换完成！YOLO 数据集保存在:", output_dir)
 