from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

model_yaml_path = r"./ultralytics/cfg/models/addv13/waveuav-yolo.yaml" 
data_yaml_path = r'./ultralytics/cfg/datasets/VisDrone.yaml'

if __name__ == '__main__':
    model = YOLO(model_yaml_path)
    results = model.train(
        data=data_yaml_path,
        imgsz=640,
        epochs=300,
        batch=16,
        workers=32,
        
        amp=False, 
        
        project='runs/train',
        name='exp_waveuav-yolo', 
        exist_ok=True,
        deterministic=False,  
    
        nwdloss=False,      
        iou_ratio=0.6,      
        cos_lr=False,       
        erasing=0.4        
    )