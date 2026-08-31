from ultralytics import YOLO

if __name__ == "__main__":
    model_path = r"./runs/V13train/exp_yolov13s_B3/weights/last.pt"
    data_path = r"./ultralytics/cfg/datasets/VisDrone.yaml"
    
    model = YOLO(model_path)
    
    metrics = model.val(
        val=True,  
        data=data_path,
        split="test",  
        batch=1,  
        imgsz=640,        
        device='0',  
        augment=False,    # 🌟 关键点2：果断关掉害人的 TTA！
        conf=0.001,       # 保持极低的置信度，让更多框进入评估环节计算mAP
        iou=0.6,         
        project="runs/test",  
        name="exp",  
        plots=True,  
    )
    # ... 在 metrics = model.val(...) 之后添加 ...
    
    print("\n" + "="*45)
    print("🏆 学术标准评估指标 (Paper Metrics) 🏆")
    print("="*45)
    print(f"mAP50-95 : {metrics.box.map:.4f}")  
    print(f"mAP50    : {metrics.box.map50:.4f}")  
    print(f"mAP75    : {metrics.box.map75:.4f}")
    
    # 提取时间字典 (单位: ms)
    speed_dict = metrics.speed
    preprocess_ms = speed_dict['preprocess']
    inference_ms = speed_dict['inference']
    postprocess_ms = speed_dict['postprocess']
    
    # 学术标准端到端计算
    total_time_ms = preprocess_ms + inference_ms + postprocess_ms
    fps = 1000.0 / total_time_ms if total_time_ms > 0 else 0.0
    
    print("-" * 45)
    print(f"⚡ 预处理 (Preprocess) : {preprocess_ms:.2f} ms")
    print(f"⚡ 纯推理 (Inference)  : {inference_ms:.2f} ms")
    print(f"⚡ 后处理 (NMS等)      : {postprocess_ms:.2f} ms")
    print(f"🚀 端到端总延迟        : {total_time_ms:.2f} ms/img")
    print(f"🚀 综合 FPS            : {fps:.2f} Frames/s")
    print("="*45 + "\n")