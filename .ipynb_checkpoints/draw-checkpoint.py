import os
import cv2
import numpy as np
from ultralytics import YOLO

if __name__ == "__main__":
    # ================= 1. 部署主将与路径 =================
    baseline_path = r"./runs/V13train/exp_yolov13s/weights/best.pt"  # 替换为您的 baseline 权重
    ours_path = r"./runs/V13train/exp_yolov13s_B3/weights/best.pt"  # 替换为您的 ours 权重
    test_images_dir = r"/root/YOLOv13_AIguai/datasets/VisDrone2019/VisDrone2019-DET-test-dev/images" # 替换为实际图片路径
    
    
    # 创建一个新的文件夹用来保存这 15 张图
    save_dir = r"./qualitative_results_top15"
    os.makedirs(save_dir, exist_ok=True)

    # 军师为您整理的 Top 15 完整名单（已从终端记录提取）
    top_15_images = [
        "9999952_00000_d_0000145.jpg",
        "0000074_12322_d_0000024.jpg",
        "0000320_03950_d_0000011.jpg",
        "0000063_12500_d_0000014.jpg",
        "9999952_00000_d_0000074.jpg",
        "0000074_13875_d_0000027.jpg",
        "0000063_00500_d_0000001.jpg",
        "0000011_01955_d_0000004.jpg",
        "9999979_00000_d_0000052.jpg",
        "0000063_07000_d_0000008.jpg",
        "9999938_00000_d_0000254.jpg",
        "9999952_00000_d_0000112.jpg",
        "9999952_00000_d_0000205.jpg",
        "9999979_00000_d_0000018.jpg",
        "0000011_01350_d_0000003.jpg"
    ]

    print("🎨 画师已就位，开始批量绘制 Top 15 对比神图...")
    model_base = YOLO(baseline_path)
    model_ours = YOLO(ours_path)

    for img_name in top_15_images:
        img_path = os.path.join(test_images_dir, img_name)
        if not os.path.exists(img_path):
            print(f"⚠️ 找不到图片: {img_path}")
            continue

        print(f"正在绘制: {img_name}")
        
        # 运行推理 (conf=0.25 保证画面干净，不被低置信度框干扰)
        res_base = model_base.predict(img_path, conf=0.25, imgsz=640, verbose=False)[0]
        res_ours = model_ours.predict(img_path, conf=0.25, imgsz=640, verbose=False)[0]

        # 调用 YOLO 自带的 plot 方法画框
        img_base_plotted = res_base.plot(line_width=2, font_size=2)
        img_ours_plotted = res_ours.plot(line_width=2, font_size=2)

        # 加文字标题
        h, w, _ = img_base_plotted.shape
        margin = 60
        img_base_with_title = cv2.copyMakeBorder(img_base_plotted, margin, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        img_ours_with_title = cv2.copyMakeBorder(img_ours_plotted, margin, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))

        cv2.putText(img_base_with_title, f"Baseline ({len(res_base.boxes)} boxes)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.putText(img_ours_with_title, f"Ours ({len(res_ours.boxes)} boxes)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 128, 0), 3)

        # 左右拼接
        combined_img = np.hstack((img_base_with_title, img_ours_with_title))

        # 保存图片
        save_path = os.path.join(save_dir, f"Compare_{img_name}")
        cv2.imwrite(save_path, combined_img)

    print(f"\n✅ 报告主公！Top 15 对比图已全部生成，保存在 {save_dir} 文件夹中。")
    print("👉 请全部下载到本地，像选妃一样慢慢挑选！")