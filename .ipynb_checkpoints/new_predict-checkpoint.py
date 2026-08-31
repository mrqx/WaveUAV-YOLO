from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"./runs/V13train/exp_yolov13s_B3/weights/best.pt")  # 确认路径

results = model.predict(
    source="./real_world_test",
    imgsz=1024,          # 性能与精度平衡
    conf=0.15,           # 比默认略低，适合小目标
    iou=0.6,             # 保留密集目标
    max_det=300,         # 防止过多噪声
    device='0',
    save=True,
    save_txt=True,       # 可查看每个框的置信度，便于分析
    project="runs/predict",
    name="final_balanced",
    exist_ok=True,
)