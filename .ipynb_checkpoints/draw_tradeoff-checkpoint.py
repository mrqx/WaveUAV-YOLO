import matplotlib.pyplot as plt
import numpy as np

# ================= 1. 军情数据录入 =================
models = ['YOLOv5s', 'YOLOv13s\n(Baseline)', 'YOLOv10s', 'YOLOv8s', 'YOLOv11s', 'Ours']
# 按照 Params 从小到大排序一下，画折线图更好看 (5, 10, 13, 11, Ours, 8)
# 为了视觉呈现，我们直接输入
params = [7.2, 9.0, 8.0, 11.2, 9.4, 11.0]
map50 = [29.1, 29.6, 31.6, 32.0, 32.3, 33.5]

# ================= 2. 顶刊审美配置 =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial'] # 强制使用 Arial 字体
plt.rcParams['axes.linewidth'] = 1.5 # 边框加粗

fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

# 背景网格
ax.grid(True, linestyle='--', alpha=0.6, color='#b0bec5', zorder=0)

# ================= 3. 绘制散点 =================
# 定义颜色：Baseline 用显眼的蓝色，其他官方模型用低调的灰色，Ours 用耀眼的红色
colors = ['#9e9e9e', '#1f77b4', '#9e9e9e', '#9e9e9e', '#9e9e9e', '#d62728']
markers = ['o', 'o', 'o', 'o', 'o', '*']
sizes = [120, 150, 120, 120, 120, 400] # Ours 的星星要足够大

for i in range(len(models)):
    if models[i] == 'Ours':
        # 画 Ours (带红星和发光边缘)
        ax.scatter(params[i], map50[i], c=colors[i], marker=markers[i], s=sizes[i], 
                   edgecolor='black', linewidth=1.2, zorder=5, label='Ours')
    elif 'Baseline' in models[i]:
        # 画 Baseline
        ax.scatter(params[i], map50[i], c=colors[i], marker=markers[i], s=sizes[i], 
                   edgecolor='black', linewidth=1.2, zorder=4, label='Baseline')
    else:
        # 画 其他模型
        ax.scatter(params[i], map50[i], c=colors[i], marker=markers[i], s=sizes[i], 
                   edgecolor='white', linewidth=1.0, zorder=3)

# ================= 4. 添加数据标签 =================
for i in range(len(models)):
    # 微调文字位置，避免挡住点
    y_offset = -0.6 if models[i] == 'YOLOv8s' else 0.4
    x_offset = 0 if models[i] == 'Ours' else 0
    
    font_weight = 'bold' if models[i] == 'Ours' else 'normal'
    font_color = '#d62728' if models[i] == 'Ours' else 'black'
    font_size = 12 if models[i] == 'Ours' else 10
    
    ax.annotate(models[i], 
                (params[i] + x_offset, map50[i] + y_offset),
                fontsize=font_size, fontweight=font_weight, color=font_color,
                ha='center', va='bottom', zorder=6)

# ================= 5. 画龙点睛：Baseline 到 Ours 的提升箭头 =================
idx_base = models.index('YOLOv13s\n(Baseline)')
idx_ours = models.index('Ours')

# 绘制虚线箭头
ax.annotate('', xy=(params[idx_ours]-0.2, map50[idx_ours]-0.2), 
            xytext=(params[idx_base]+0.1, map50[idx_base]+0.1),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=2.0, ls='--'),
            zorder=2)

# 在箭头旁边写上震撼的 +3.9% mAP
ax.text((params[idx_ours] + params[idx_base])/2 - 0.5, 
        (map50[idx_ours] + map50[idx_base])/2 + 0.5, 
        '+3.9% mAP', color='#d62728', fontweight='bold', fontsize=12,
        rotation=55) # 调整文字角度以平行于箭头

# ================= 6. 完善坐标轴与图例 =================
ax.set_xlabel('Number of Parameters (M)', fontsize=14, fontweight='bold', labelpad=10)
ax.set_ylabel('mAP@50 (%)', fontsize=14, fontweight='bold', labelpad=10)

ax.set_xlim(6.0, 12.0)
ax.set_ylim(28.0, 35.0)
ax.tick_params(axis='both', which='major', labelsize=12)

# 添加图例
ax.legend(loc='lower right', fontsize=12, framealpha=1.0, edgecolor='black')

plt.tight_layout()

# ================= 7. 导出为顶刊必备的 PDF 矢量图 =================
save_path = "Figure1_Tradeoff_Chart.pdf"
plt.savefig(save_path, format='pdf', bbox_inches='tight')
print(f"✅ 大功告成！绝美帕累托图已保存为：{save_path}")

# 如果主公想在本地直接看一眼，取消下面这行的注释
# plt.show()