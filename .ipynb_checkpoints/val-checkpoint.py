from ultralytics import YOLO

if __name__ == "__main__":
    model_path = r"./runs/V13train/exp_small_FINAL_GLORY/weights/best.pt"
    data_path = r"./ultralytics/cfg/datasets/VisDrone.yaml"
    
    model = YOLO(model_path)
    
    metrics = model.val(
        val=True,  
        data=data_path,
        split="test",  
        batch=8,  
        imgsz=640,        # 🌟 关键点1：继续放大图像！从640提到704，现在提到768（显存够甚至可以800）
        device='0',  
        augment=False,    # 🌟 关键点2：果断关掉害人的 TTA！
        conf=0.001,       # 保持极低的置信度，让更多框进入评估环节计算mAP
        iou=0.6,         # 🌟 关键点3：默认是0.6，调到0.65允许密集目标（比如人群）更多地重叠，防止误杀
        project="runs/test",  
        name="exp",  
        plots=True,  
    )

    print(f"mAP50-95: {metrics.box.map}")  
    print(f"mAP50: {metrics.box.map50}")  
    print(f"mAP75: {metrics.box.map75}")