from ultralytics import YOLO  # 🛡️ 跑s规模
import warnings
warnings.filterwarnings('ignore')

# 👑 历史性的一刻：切入 Small (S) 规模！(11.9M 纯血性能野兽出笼)
model_yaml_path = r"./ultralytics/cfg/models/addv13/yolov13s_golden_CSFM_3.17.yaml" 
data_yaml_path = r'./ultralytics/cfg/datasets/VisDrone.yaml'

if __name__ == '__main__':
    model = YOLO(model_yaml_path)
    results = model.train(
        data=data_yaml_path,
        imgsz=640,
        epochs=300,
        
        # ⚠️ 显存预警：如果 4090 报 CUDA OOM 显存不足，请立刻将 16 改为 12 或 8！
        batch=16, 
        workers=32,
        
        # 👑 坚守主公的顶级直觉：关闭混合精度，死保微小目标，开启 FP32 物理防爆上限！
        amp=False, 
        
        project='runs/V13train',
        name='exp_small_FINAL_GLORY', # 🏆 迎接最终大结局
        exist_ok=True,
        deterministic=False,  
        
        # 🚫 不写 optimizer 和 lr0，把最强狂暴引擎交还给 YOLO 官方！
        
        # 🌟 你赖以成名的大功臣全部满血开启
        nwdloss=True,      
        iou_ratio=0.6,      
        cos_lr=False,       
        erasing=0.4        
    )