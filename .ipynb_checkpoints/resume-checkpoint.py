from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

# 原训练输出目录：runs/V13train/exp_Golden_StripAttention
# 该目录下应有 weights/last.pt 文件（训练中断时自动保存）

if __name__ == '__main__':
    # 加载上次训练的 last.pt
    model = YOLO('runs/V13train/exp_Golden_StripAttention/weights/last.pt')
    # 恢复训练（自动沿用原参数配置，继续完成剩余 epoch）
    results = model.train(resume=True)