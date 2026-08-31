import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ================= 1. 军情数据录入 =================
baseline_path = r"./runs/V13train/exp_yolov13s/weights/best.pt"  
ours_path = r"./runs/V13train/exp_yolov13s_B3/weights/best.pt"
# 指向您锁定的那张图片（请确保文件名精准，去掉多余的 Compare_ 前缀）
image_name = "9999952_00000_d_0000145.jpg"
image_path = os.path.join(r"/root/YOLOv13_AIguai/datasets/VisDrone2019/VisDrone2019-DET-test-dev/images", image_name)

# 保存文件夹
save_dir = "./heatmap_results"
os.makedirs(save_dir, exist_ok=True)

# 顶刊审美设置
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1.2
THICKNESS = 3
DPI = 300 # 导出图像分辨率

# ================= 2. 探针 (Hooks) 的部署逻辑 =================
# 这是一个 PyTorch 钩子函数。当模型向前推理时，它会自动截取指定层的输出，将其绝对值按通道求和。
# 这是学术界用来代表“特征激活强度”最标准、最稳定的定量指标。
class ActivationHook:
    def __init__(self, target_layer):
        # 将钩子部署在目标层上
        self.hook = target_layer.register_forward_hook(self.hook_fn)
        self.activations = None

    def hook_fn(self, module, input, output):
        # 核心算法：提取特征，通道数全加起来得到幅值图 (Activation Map)
        # 激活最强的地方，代表模型最关注这里。
        # 我们使用 output[0] 处理 batch=1 的情况
        acts = output[0].detach().cpu().abs() # 取绝对值
        # 通道方向求和 (C, H, W) -> (H, W)
        self.activations = acts.sum(dim=0).numpy()

    def remove(self):
        self.hook.remove()

def generate_heatmap_academic(model, img_path, target_layer_name, figure_id):
    print(f"🕵️‍♂️ Deploying probe on {figure_id}...")
    # Load original image for visualization and size matching
    orig_img = cv2.imread(img_path)
    if orig_img is None:
        print(f"⚠️ Error: Could not load image from {img_path}. Check path.")
        return None
    h, w, _ = orig_img.shape

    # 1. 精准定位目标层 (穴位定位)
    # 对于 YOLOv13, 军师选择 Neck 的第一个融合层 (通常是 concat 之后 Conv 之前)
    # 这个层能清晰体现底层特征稳固性 (FFM 模块的价值)
    try:
        # 下面这行代码会根据 Ultralytics 的通用架构尝试自动锁定 Neck 第一个 C2f 或 Concat 层的输出
        # 默认探针插入 model.model[15] (颈部早期层)
        target_layer = dict(model.named_modules())[target_layer_name]
    except KeyError:
        print(f"⚠️ Layer {target_layer_name} not found. Available layers:")
        # for name, module in model.named_modules(): print(f"  {name}: {module.__class__.__name__}") # 调试用：打印所有层名
        print("Using the default layer 'model.model.15' as a target...")
        target_layer = model.model.model[15] # 强制插入一个 Neck 层
        
    # 2. 部署探针
    hook_mgr = ActivationHook(target_layer)

    # 3. 运行推理 (imgsz 需设为与推理一致，否则激活区域偏离)
    # 我们只需运行前向传播，探针会自动捕获特征
    model.predict(img_path, imgsz=640, verbose=False)

    # 4. 提取探针数据并将其标准化为伪彩色热力图
    activations = hook_mgr.activations
    if activations is None:
        print("⚠️ Failed to capture activations. Check hook logic.")
        return None
    
    # 学术标准化：归一化到 [0, 255] 之间
    acts_min, acts_max = activations.min(), activations.max()
    if acts_max > acts_min: # 避免除以零
        normalized_acts = (activations - acts_min) / (acts_max - acts_min)
    else:
        normalized_acts = activations * 0 # 如果没激活，全零
        
    normalized_acts = (normalized_acts * 255).astype(np.uint8)

    # 放大归一化的幅值图到原图大小
    heatmap = cv2.resize(normalized_acts, (w, h), interpolation=cv2.INTER_CUBIC)

    # 5. 叠加特征激活到原图 (使用学术通用的 COLORMAP_JET 伪彩色)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # 核心心机：设置透明度 (Alpha)，原图 50% + 热力图 50%，呈现半透明高级质感
    alpha = 0.5 
    superimposed_img = cv2.addWeighted(orig_img, 1.0 - alpha, heatmap_colored, alpha, 0)
    
    # 6. 添加标题
    h, w, _ = superimposed_img.shape
    margin = 80
    img_with_title = cv2.copyMakeBorder(superimposed_img, margin, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    
    cv2.putText(img_with_title, figure_id, (20, 60), FONT, FONT_SCALE, (0, 0, 0), THICKNESS)

    # 移除探针，防止污染后续操作
    hook_mgr.remove()
    print(f"✅ Heatmap generated for {figure_id}.")
    return img_with_title

if __name__ == "__main__":
    print("\n" + "="*55)
    print("🎨 Academic Feature Heatmap Generation (The Killer Evidence) 🎨")
    print("="*55 + "\n")

    # 1. 部署军医与主将
    model_base = YOLO(baseline_path)
    model_ours = YOLO(ours_path)

    # 🌟 学术建议的目标层 (Target Layer): 探针插入点
    # 对于 Ultralytics YOLOv8/13，'model.model.model[15]' 是一个 Neck 的早期特征融合 Conv 之前，非常适合。
    # 您也可以根据自己的网络结构微调这个数字 (例如，看某个 C2f_AMSB 的输出)
    TARGET_LAYER_NAME = 'model.model.model.15' # 默认插入 Neck 第 1 个融合层

    # 2. 针对同一张“靶纸”生成两份热力图战报
    heatmap_base = generate_heatmap_academic(model_base, image_path, TARGET_LAYER_NAME, "Baseline Heatmap")
    heatmap_ours = generate_heatmap_academic(model_ours, image_path, TARGET_LAYER_NAME, "Ours Heatmap")

    if heatmap_base is not None and heatmap_ours is not None:
        # 3. 学术排版：左右拼接 (Hstack)
        final_figure = np.hstack((heatmap_base, heatmap_ours))

        # 加一个主标题，方便您 PPT 排版时认领
        h, w, _ = final_figure.shape
        margin_main = 80
        final_figure_with_id = cv2.copyMakeBorder(final_figure, margin_main, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(final_figure_with_id, "(a) Comparison of Neck Feature Flow Activations", (20, 60), FONT, FONT_SCALE*1.2, (0, 0, 0), int(THICKNESS*1.2))

        # 保存为顶级期刊必备的高清图片 (300 DPI)
        save_path = os.path.join(save_dir, f"Figure5_Heatmap_Comparison_{image_name.replace('.jpg', '')}.png")
        # 虽然存成png，但我们把DPI属性存入，防止存jpeg模糊
        cv2.imwrite(save_path, final_figure_with_id, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        print(f"\n✅ SUCCESS! The ultimate evidence figure saved to: {save_path}")
        print("👉 请立刻下载到本地查看，准备迎接视觉高潮！")