# from ultralytics import YOLO
# import warnings
# warnings.filterwarnings('ignore')

# model_yaml_path = r"./ultralytics/cfg/models/addv13/yolov13n_golden_CSFM_3.16.yaml" # 👈 注意是用 n (Nano)
# data_yaml_path = r'./ultralytics/cfg/datasets/VisDrone.yaml'

# if __name__ == '__main__':
#     model = YOLO(model_yaml_path)
#     results = model.train(
#         data=data_yaml_path,
#         imgsz=640,
#         epochs=300,
#         batch=16,
#         workers=32,
        
#         amp=True, # 🌟 开启混合精度
        
#         project='runs/V13train',
#         name='exp_nano_V3_Safe', # 🌟 命名为 V3_Safe，验证防爆版的底线实力
#         exist_ok=True,
#         deterministic=False,  
        
#         optimizer='AdamW', 
#         lr0=0.001,         
#         weight_decay=0.01, 
        
#         nwdloss=True,      # 🌟 NWD 大功臣必须开启
        
#         iou_ratio=0.6,      
#         cos_lr=False,       
#         erasing=0.4        
#     )

from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

model_yaml_path = r"./ultralytics/cfg/models/addv13/yolov13s_B2_FullPAD.yaml" 
data_yaml_path = r'./ultralytics/cfg/datasets/VisDrone.yaml'

if __name__ == '__main__':
    model = YOLO(model_yaml_path)
    results = model.train(
        data=data_yaml_path,
        imgsz=640,
        epochs=300,
        batch=16,
        workers=32,
        
        amp=False, # 🌟 底层护体
        
        project='runs/V13train',
        name='exp_yolov13s_B2_FullPAD', # 🏆 迎接大结局
        exist_ok=True,
        deterministic=False,  
        momentum=0.98,
        # 🚫 删除了 optimizer='AdamW'！让 YOLO 自动分配它最拿手的高动量 SGD！找回 0.303 的狂爆拟合！
        
        nwdloss=False,      
        iou_ratio=0.6,      
        cos_lr=False,       
        erasing=0.4        
    )