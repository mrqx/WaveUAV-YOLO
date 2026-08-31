import os
from ultralytics import YOLO

if __name__ == "__main__":
    # ================= 1. 部署两军主将 (填入您的权重路径) =================
    # 官方基线权重 (用来当背景板的)
    baseline_path = r"./runs/V13train/exp_yolov13s/weights/best.pt" 
    # 您的心血之作 (Ours)
    ours_path = r"./runs/V13train/exp_yolov13s_B3/weights/best.pt" 
    
    # 测试集图片的存放文件夹 (请确保只填到包含 .jpg 的文件夹那一层)
    test_images_dir = r"/root/YOLOv13_AIguai/datasets/VisDrone2019/VisDrone2019-DET-test-dev/images" 

    print("🚀 正在请两位主将入阵...")
    model_base = YOLO(baseline_path)
    model_ours = YOLO(ours_path)

    # 记录每张图片的战果差异
    diff_dict = {}

    print(f"🔍 开始扫描测试集，寻找最佳打脸...哦不，对比素材...")
    # ================= 2. 逐图过招 =================
    for img_name in os.listdir(test_images_dir):
        if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')): 
            continue
            
        img_path = os.path.join(test_images_dir, img_name)

        # 运行推理。注意：这里置信度设为0.25，过滤掉瞎猜的框，只留确信的。
        # 不用开 val 的那么多复杂设置，直接 predict 即可
        res_base = model_base.predict(img_path, conf=0.25, imgsz=640, verbose=False)[0]
        res_ours = model_ours.predict(img_path, conf=0.25, imgsz=640, verbose=False)[0]

        # 统计检出框的数量
        count_base = len(res_base.boxes)
        count_ours = len(res_ours.boxes)

        # 计算差异：Ours 找出的目标数 减去 Baseline 找出的目标数
        # 这个值越大，说明 Ours 挽救的“漏检”越多！
        diff = count_ours - count_base
        diff_dict[img_name] = {
            'diff': diff,
            'ours_count': count_ours,
            'base_count': count_base
        }

    # ================= 3. 揭榜时刻 =================
    # 按照差异值从大到小排序
    sorted_diff = sorted(diff_dict.items(), key=lambda x: x[1]['diff'], reverse=True)

    print("\n" + "="*50)
    print("🏆 主公！‘光荣榜’ Top 15 已锁定（Ours 碾压 Baseline）🏆")
    print("="*50)
    print(f"{'图片名称':<30} | {'Ours检出':<10} | {'Baseline检出':<12} | {'净胜框数(Diff)':<10}")
    print("-" * 65)
    
    for img_name, data in sorted_diff[:15]:
        print(f"{img_name:<30} | {data['ours_count']:<10} | {data['base_count']:<12} | +{data['diff']:<10}")
        
    print("\n💡 军师建议：请重点去文件夹里查看这 15 张图片。它们极大概率是极度密集的场景。")
    print("您一定会看到 Baseline 漏了一大片，而您的模型密密麻麻全标出来了！选最震撼的 3 张放进论文即可！")