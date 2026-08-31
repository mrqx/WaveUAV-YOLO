import cv2
import numpy as np
import os

# ================= 军师学术配置区 =================
SAVE_DIR = "./magnified_figures_academic" # 保存到专属的新文件夹
os.makedirs(SAVE_DIR, exist_ok=True)

# 换用更具学术感的冷峻字体 (类似 Arial / Times New Roman)
FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE = 1.2  
THICKNESS = 2
ROI_COLOR = (0, 215, 255) # 学术黄 (稍微带点金，极其醒目但不刺眼)

# ================= 核心：绘制视觉引导虚线 =================
def draw_dashed_line(img, pt1, pt2, color, thickness=2, dash_length=15):
    """绘制两点之间的虚线，产生梯形 3D 视觉拉伸效果"""
    dist = np.linalg.norm(np.array(pt1) - np.array(pt2))
    if dist == 0: return
    dashes = max(1, int(dist / dash_length))
    for i in range(dashes):
        if i % 2 == 0: # 只画偶数段，形成虚线
            start_r = i / dashes
            end_r = (i + 1) / dashes
            start = (int(pt1[0]*(1-start_r) + pt2[0]*start_r), int(pt1[1]*(1-start_r) + pt2[1]*start_r))
            end = (int(pt1[0]*(1-end_r) + pt2[0]*end_r), int(pt1[1]*(1-end_r) + pt2[1]*end_r))
            cv2.line(img, start, end, color, thickness, cv2.LINE_AA) # 开启抗锯齿，线条极度平滑

# ================= 主流程 =================
def create_academic_zoom_figure(combined_image_path, crop_x, crop_y, crop_w, crop_h, figure_id):
    print(f"🚀 正在精雕细琢顶刊神图: {figure_id}...")
    
    combined_img = cv2.imread(combined_image_path)
    if combined_img is None:
        print(f"⚠️ 找不到图片: {combined_image_path}")
        return

    full_h, full_w, _ = combined_img.shape
    orig_w = full_w // 2 

    # 🌟 1. 顶刊化洗白：盖上深灰色高级底条 (遮挡原来的 60 像素白边和红绿字)
    header_h = 60
    cv2.rectangle(combined_img, (0, 0), (full_w, header_h), (45, 45, 45), -1)
    
    # 🌟 2. 打上冷静客观的学术标题 (纯白色)
    text1 = "(a) Baseline (YOLOv13s)"
    text2 = "(b) Ours (Enhanced Architecture)"
    (tw1, th1), _ = cv2.getTextSize(text1, FONT, FONT_SCALE, THICKNESS)
    text_y = (header_h + th1) // 2
    cv2.putText(combined_img, text1, (30, text_y), FONT, FONT_SCALE, (255, 255, 255), THICKNESS, cv2.LINE_AA)
    cv2.putText(combined_img, text2, (orig_w + 30, text_y), FONT, FONT_SCALE, (255, 255, 255), THICKNESS, cv2.LINE_AA)
    
    # 坐标边界检查 (防止截取框跑到黑色标题栏里去)
    x1, y1 = max(0, crop_x), max(header_h, crop_y)
    x2, y2 = min(orig_w, x1 + crop_w), min(full_h, y1 + crop_h)

    # 🌟 3. 画黄色学术实线指示框
    img_with_rects = combined_img.copy()
    roi_thick = 3
    cv2.rectangle(img_with_rects, (x1, y1), (x2, y2), ROI_COLOR, roi_thick)
    cv2.rectangle(img_with_rects, (x1 + orig_w, y1), (x2 + orig_w, y2), ROI_COLOR, roi_thick)

    # ---------------- 截取局部并放大 (极其纯净，不要文字和边框) ----------------
    baseline_crop = combined_img[y1:y2, x1:x2].copy()
    ours_crop = combined_img[y1:y2, x1 + orig_w : x2 + orig_w].copy()

    if baseline_crop.size == 0 or ours_crop.size == 0:
        print(f"⚠️ Error: 截取区域为空！请检查 crop_y 是否越界。")
        return

    # 放大图片至填满半屏宽度
    target_w = orig_w
    target_h = int(baseline_crop.shape[0] * (target_w / baseline_crop.shape[1]))
    baseline_zoom = cv2.resize(baseline_crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    ours_zoom = cv2.resize(ours_crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    # 给放大的图画一圈黄色的细边框，显得更精致
    cv2.rectangle(baseline_zoom, (0, 0), (target_w-1, target_h-1), ROI_COLOR, 2)
    cv2.rectangle(ours_zoom, (0, 0), (target_w-1, target_h-1), ROI_COLOR, 2)

    bottom_row = np.hstack((baseline_zoom, ours_zoom))
    
    # 🌟 4. 加入纯白缝隙，让虚线有“呼吸感”
    gap_height = 40 
    gap = np.full((gap_height, full_w, 3), (255, 255, 255), dtype=np.uint8)

    # 垂直拼接为最终大图
    final_figure = np.vstack((img_with_rects, gap, bottom_row))

    # 🌟 5. 绝杀：画视觉拉伸引导虚线！ 🌟
    # Baseline 的虚线 (从黄框底部两角，连到底部放大图的左右上角)
    draw_dashed_line(final_figure, (x1, y2), (0, full_h + gap_height), ROI_COLOR, 2)
    draw_dashed_line(final_figure, (x2, y2), (orig_w, full_h + gap_height), ROI_COLOR, 2)

    # Ours 的虚线
    draw_dashed_line(final_figure, (x1 + orig_w, y2), (orig_w, full_h + gap_height), ROI_COLOR, 2)
    draw_dashed_line(final_figure, (x2 + orig_w, y2), (full_w, full_h + gap_height), ROI_COLOR, 2)

    save_name = f"Academic_Fig4_{figure_id}.jpg"
    save_path = os.path.join(SAVE_DIR, save_name)
    cv2.imwrite(save_path, final_figure) 
    print(f"✅ Success! 顶刊排版神图已保存至: {save_path}")

# ================= 批量执行区 =================
print("\n" + "="*50)
print("🎓 Academic Zoom-in Figure Generation 🎓")
print("="*50 + "\n")

# 注意：请确保这些图片路径是指向您上一步生成的带有红绿大字的图！
base_dir = r"./qualitative_results_new"

image1_path = os.path.join(base_dir, "Compare_9999952_00000_d_0000145.jpg")
try:
    create_academic_zoom_figure(image1_path, crop_x=371, crop_y=163, crop_w=220, crop_h=120, figure_id="a_Night_Parking")
except Exception as e: print(e)

image2_path = os.path.join(base_dir, "Compare_9999952_00000_d_0000074.jpg")
try:
    create_academic_zoom_figure(image2_path, crop_x=390, crop_y=230, crop_w=250, crop_h=100, figure_id="b_Highway_Arc")
except Exception as e: print(e)

image3_path = os.path.join(base_dir, "Compare_9999979_00000_d_0000052.jpg")
try:
    
    create_academic_zoom_figure(image3_path, crop_x=295, crop_y=598, crop_w=135, crop_h=130, figure_id="c_Dense_Motorcycles")
except Exception as e: print(e)

print("\n🎉 报告主公！带有深灰学术标题与黄色梯形拉伸虚线的终极对比图已生成！您可以直接插入论文了！")