# 四顶点标注：格式验证，不是检测评测

[项目首页](../README.md) · [转换实现](../toyoloobb.py) · [可执行合成例](../examples/verify_obb.py)

![同一个合成四边形的水平外接框面积 2000 像素平方，有向框面积 1000 像素平方。](figures/obb-conversion.png)

输入图像大小 200×100，顶点为 `(20,20), (60,40), (50,60), (10,40)`。横坐标除以 200，纵坐标除以 100，再乘回图像尺寸可恢复四个顶点；鞋带公式给有向框面积 1000，外接矩形面积 2000。`python examples/verify_obb.py` 会实际调用转换器、核验类别与 8 个坐标。

该图沿用既有合成格式示例。公开副本没有可确认展示权限的同场景原图、去噪图与预测结果组，因此不制作伪造的检测对照。当前证据支持标签转换与工程流程，不支持 mAP 或去噪带来精度增益的结论。

个人测试 YOLO11s、尝试 SARATR-X 迁移；团队最终 YOLO11m 在外部平台训练。模型归属 [Ultralytics](https://github.com/ultralytics/ultralytics) 与 [SARATR-X](https://github.com/waterdisappear/SARATR-X)，本仓保存的训练入口不等于本人完成了所有上游模型研究。
