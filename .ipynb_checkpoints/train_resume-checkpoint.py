from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

# 🌟 关键：这里的路径不再是 yaml 结构文件，而是你上次中断时保存的最后一次权重
model_weights_path = r"runs/V13train/exp_small_Golden_CSFM_3.17_v2/weights/last.pt"

if __name__ == '__main__':
    # 加载中断时的模型权重
    model = YOLO(model_weights_path)
    
    # 启动断点续训
    results = model.train(
        resume=True,          # 自动继承中断前的所有进度和超参数配置
        deterministic=False   # 🌟 强制覆盖：关闭确定性算法，完美避开布尔索引崩溃的 Bug
    )