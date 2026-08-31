import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ================= 1. 配置路径 (请确保路径正确) =================
baseline_path = r"./runs/V13train/exp_yolov13s/weights/best.pt"  
ours_path = r"./runs/V13train/exp_yolov13s_B3/weights/best.pt"
image_name = "9999952_00000_d_0000145.jpg" 
image_path = os.path.join(r"/root/YOLOv13_AIguai/datasets/VisDrone2019/VisDrone2019-DET-test-dev/images", image_name)

save_dir = "./heatmap_results"
os.makedirs(save_dir, exist_ok=True)

# 绘图字体设置
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.8
THICKNESS = 2

# ================= 2. 探针 (Hooks) =================
class ActivationHook:
    def __init__(self, target_layer):
        self.hook = target_layer.register_forward_hook(self.hook_fn)
        self.activations = None

    def hook_fn(self, module, input, output):
        # 提取输出绝对值并沿通道求平均
        acts = output[0].detach().cpu().abs()
        self.activations = acts.mean(dim=0).numpy()

    def remove(self):
        self.hook.remove()

def generate_enhanced_edge_feature(model, img_path, target_layer_name, title):
    print(f"🕵️‍♂️ Deploying probe on {title}...")
    orig_img = cv2.imread(img_path)
    h, w, _ = orig_img.shape

    # 锁定指定层
    target_layer = dict(model.named_modules())[target_layer_name]
    hook_mgr = ActivationHook(target_layer)

    # 推理
    model.predict(img_path, imgsz=640, verbose=False)
    activations = hook_mgr.activations
    hook_mgr.remove()

    if activations is None:
        return None
    
    # 放大并进行局部裁剪 (ROI)
    act_resized = cv2.resize(activations, (w, h), interpolation=cv2.INTER_CUBIC)
    x1, y1, x2, y2 = int(w * 0.4), int(h * 0.4), int(w * 0.8), int(h * 0.8) 
    roi_act = act_resized[y1:y2, x1:x2]

    # 百分位数截断归一化
    p_min, p_max = np.percentile(roi_act, 2), np.percentile(roi_act, 99)
    roi_norm = np.clip((roi_act - p_min) / (p_max - p_min + 1e-8), 0, 1)
    
    # 转为灰度 -> 伪彩色
    gray_feature = (roi_norm * 255).astype(np.uint8)
    zoomed_feature = cv2.resize(gray_feature, (400, 400), interpolation=cv2.INTER_NEAREST)
    feature_bgr = cv2.applyColorMap(zoomed_feature, cv2.COLORMAP_BONE)
    
    # 加标题边框
    img_with_title = cv2.copyMakeBorder(feature_bgr, 50, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(img_with_title, title, (15, 35), FONT, FONT_SCALE, (0, 0, 0), THICKNESS)
    return img_with_title

# ================= 3. 主逻辑 =================
if __name__ == "__main__":
    model_base = YOLO(baseline_path)
    model_ours = YOLO(ours_path)
    TARGET_LAYER_NAME = 'model.model.3' # 必须确保你的模型结构里有这一层

    f1 = generate_enhanced_edge_feature(model_base, image_path, TARGET_LAYER_NAME, "(a) Baseline: Stride-2")
    f2 = generate_enhanced_edge_feature(model_ours, image_path, TARGET_LAYER_NAME, "(b) Ours: WHFD Module")

    if f1 is not None and f2 is not None:
        # 生成差分图
        b_gray = f1[50:, :, 0].astype(np.float32)
        o_gray = f2[50:, :, 0].astype(np.float32)
        diff_norm = np.clip(np.abs(o_gray - b_gray) * 3, 0, 255).astype(np.uint8)
        diff_bgr = cv2.applyColorMap(diff_norm, cv2.COLORMAP_BONE)
        f3 = cv2.copyMakeBorder(diff_bgr, 50, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(f3, "(c) Difference (Edge Gain)", (15, 35), FONT, FONT_SCALE, (0, 0, 0), THICKNESS)

        # 拼接并保存
        final = np.hstack((f1, f2, f3))
        save_path = os.path.join(save_dir, f"WHFD_TRIO_Comparison.png")
        cv2.imwrite(save_path, final)
        print(f"\n✅ SUCCESS! Evidence saved: {save_path}")