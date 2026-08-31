import cv2
import numpy as np
import os

# ================= Configurations =================
SCALE_FACTOR = 4.0 
SAVE_DIR = "./magnified_figures_640p"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1.0  
THICKNESS = 2

# ================= Functions =================
def create_zoom_figure(combined_image_path, crop_x, crop_y, crop_w, crop_h, scale, figure_id, title_text):
    print(f"🚀 Processing: {combined_image_path}...")
    
    combined_img = cv2.imread(combined_image_path)
    if combined_img is None:
        print(f"⚠️ Error: Could not load image from {combined_image_path}. Check path.")
        return

    full_h, full_w, _ = combined_img.shape
    orig_w = full_w // 2 

    # Coordinate boundary check
    x1, y1 = max(0, crop_x), max(0, crop_y)
    x2, y2 = min(orig_w, x1 + crop_w), min(full_h, y1 + crop_h)

    # 截取局部前，先把原图复制一份，用来画指示框
    img_with_rects = combined_img.copy()
    
    # 🌟 新增绝杀功能：在原图上画出黄色的虚线/实线框，指示放大的区域
    roi_color = (0, 255, 255) # 黄色，醒目且学术
    roi_thick = 3
    # 画在 Baseline 侧
    cv2.rectangle(img_with_rects, (x1, y1), (x2, y2), roi_color, roi_thick)
    # 画在 Ours 侧
    cv2.rectangle(img_with_rects, (x1 + orig_w, y1), (x2 + orig_w, y2), roi_color, roi_thick)

    # 截取局部 (Crop from the original clean image, not the one with rects drawn)
    baseline_crop = combined_img[y1:y2, x1:x2]
    ours_crop = combined_img[y1:y2, x1 + orig_w : x2 + orig_w]

    if baseline_crop.size == 0 or ours_crop.size == 0:
        print(f"⚠️ Error: ROI is empty for {figure_id}. Coordinates out of bounds!")
        print(f"  -> Your requested Y was {crop_y}, but image height is only {full_h}.")
        return

    # Magnify
    new_size = (int(baseline_crop.shape[1] * scale), int(baseline_crop.shape[0] * scale))
    baseline_zoom = cv2.resize(baseline_crop, new_size, interpolation=cv2.INTER_CUBIC)
    ours_zoom = cv2.resize(ours_crop, new_size, interpolation=cv2.INTER_CUBIC)

    # Labels
    margin = 50 
    baseline_zoom_with_label = cv2.copyMakeBorder(baseline_zoom, margin, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(baseline_zoom_with_label, "Baseline Zoom-in", (20, 35), FONT, FONT_SCALE, (0, 0, 255), THICKNESS) 

    ours_zoom_with_label = cv2.copyMakeBorder(ours_zoom, margin, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(ours_zoom_with_label, "Ours Zoom-in", (20, 35), FONT, FONT_SCALE, (0, 128, 0), THICKNESS) 

    # Arrange
    bottom_row = np.hstack((baseline_zoom_with_label, ours_zoom_with_label))
    target_w = img_with_rects.shape[1]
    target_h = int(bottom_row.shape[0] * (target_w / bottom_row.shape[1]))
    bottom_row_resized = cv2.resize(bottom_row, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    # 🌟 拼接上下两部分 (带指示框的原图 + 放大的局部图)
    final_figure = np.vstack((img_with_rects, bottom_row_resized))

    # 🗡️ 军师一刀切！删掉所有 margin_top 和加 title_text 的代码！
    # 直接保存最纯净的学术排版图！

    save_name = f"Figure4_{figure_id}.jpg"
    save_path = os.path.join(SAVE_DIR, save_name)
    
    # 注意这里保存的是 final_figure，没有加黑边和主标题
    cv2.imwrite(save_path, final_figure) 
    print(f"✅ Success! Pure academic figure saved to: {save_path}")

# ================= Execution (主公专属：3张绝杀图批量生成) =================
print("\n" + "="*50)
print("🎨 Academic Zoom-in Figure Generation for 640p Results 🎨")
print("="*50 + "\n")

# ----------------- 🗡️ 斩杀图 1: 暗夜幽灵捕手 -----------------
image1_path = r"./qualitative_results/Compare_9999952_00000_d_0000145.jpg" 
try:
    create_zoom_figure(
        image1_path, 
        crop_x=371, crop_y=163, crop_w=220, crop_h=120, scale=4.0,  
        figure_id="a_Night_Parking",
        title_text="(a) Comparison on Night Low-light Parking Scene" # 🌟 统一高级标题
    )
except Exception as e:
    print(f"⚠️ Failed image1: {e}")

# ----------------- 🗡️ 斩杀图 2: 曲线救国 -----------------
image2_path = r"./qualitative_results/Compare_9999952_00000_d_0000074.jpg" 
try:
    create_zoom_figure(
        image2_path, 
        crop_x=390, crop_y=230, crop_w=250, crop_h=100, scale=4.0,  
        figure_id="b_Highway_Arc",
        title_text="(b) Comparison on Curved Highway Scene" # 🌟 统一高级标题
    )
except Exception as e:
    print(f"⚠️ Failed image2: {e}")

# ----------------- 🗡️ 斩杀图 3: 摩托车阵突围 -----------------
image3_path = r"./qualitative_results_top15/Compare_9999979_00000_d_0000052.jpg" 
try:
    # ⚠️ 军师提醒：您的 crop_y 填了 598，但 YOLO 的 640p 图高度通常只有 360 到 480！
    # 如果这里报错 "ROI is empty"，请把 598 改小一点，比如 280 或 300！
    create_zoom_figure(
        image3_path, 
        crop_x=295, crop_y=598, crop_w=135, crop_h=130, scale=4.0,  
        figure_id="c_Dense_Motorcycles",
        title_text="(c) Comparison on Dense Motorcycles Scene" # 🌟 统一高级标题
    )
except Exception as e:
    print(f"⚠️ Failed image3: {e}")

print("\n🎉 报告主公！三军已配备『定位瞄准镜』突袭完毕，请前往保存文件夹检阅战果！")