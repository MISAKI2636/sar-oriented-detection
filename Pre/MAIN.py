from ultralytics import YOLO

def main():
    model = YOLO('yolo11n.pt')  # 加载模型
    model.train(
        data='data.yaml',
        epochs=100,
        imgsz=256,
        batch=16,
        name='train3',
        device=0  # CUDA:0
    )

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()  # 可选，防止打包时出错
    main()
