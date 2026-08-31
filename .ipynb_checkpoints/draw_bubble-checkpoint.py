import matplotlib.pyplot as plt
import numpy as np

# ================= 1. 军情数据录入 (三维数据) - 维持原样，绝对完美的数据结构 =================
models = ['YOLOv5s', 'YOLOv13s\n(Baseline)', 'YOLOv10s', 'YOLOv8s', 'YOLOv11s', 'Ours']
params = [7.2, 9.0, 8.0, 11.2, 9.4, 11.0]      # X轴
map50 = [29.1, 29.6, 31.6, 32.0, 32.3, 33.5]   # Y轴
gflops = [16.5, 20.7, 21.6, 28.7, 21.5, 30.6]  # 气泡大小 (Z轴)

# ================= 2. 顶刊审美配置 - 维持原样，Arial字体，加粗边框 =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial'] # 强制使用 Arial 字体
plt.rcParams['axes.linewidth'] = 1.5 # 边框加粗

fig, ax = plt.subplots(figsize=(9, 6.5), dpi=300)
# 微调网格线颜色，使其更低调大气
ax.grid(True, linestyle='--', alpha=0.4, color='#cfd8dc', zorder=0)

# ================= 3. 绘制三维气泡 (核心图表不修改坐标，只为完美排版) =================
colors = ['#9e9e9e', '#1f77b4', '#9e9e9e', '#9e9e9e', '#9e9e9e', '#d62728']
markers = ['o', 'o', 'o', 'o', 'o', 'o'] 

# 将 GFLOPs 放大一定倍数，转化为气泡的视觉面积
size_multiplier = 30 
bubble_sizes = [g * size_multiplier for g in gflops]

for i in range(len(models)):
    edge_color = 'black' if models[i] in ['Ours', 'YOLOv13s\n(Baseline)'] else 'white'
    line_width = 1.5 if models[i] in ['Ours', 'YOLOv13s\n(Baseline)'] else 1.0
    alpha_val = 0.9 if models[i] == 'Ours' else 0.7 
    
    ax.scatter(params[i], map50[i], s=bubble_sizes[i], c=colors[i], 
               marker=markers[i], alpha=alpha_val, edgecolor=edge_color, 
               linewidth=line_width, zorder=4)

# ================= 4. 添加数据标签 =================
for i in range(len(models)):
    y_offset = 0.4 if models[i] == 'Ours' else -0.5
    if models[i] == 'YOLOv11s': y_offset = 0.4
    
    font_weight = 'bold' if models[i] == 'Ours' else 'normal'
    font_color = '#d62728' if models[i] == 'Ours' else 'black'
    
    ax.annotate(models[i], 
                (params[i], map50[i] + y_offset),
                fontsize=11, fontweight=font_weight, color=font_color,
                ha='center', va='center', zorder=6)

# ================= 5. 画龙点睛：Baseline 提升箭头 =================
idx_base = models.index('YOLOv13s\n(Baseline)')
idx_ours = models.index('Ours')

ax.annotate('', xy=(params[idx_ours]-0.2, map50[idx_ours]-0.2), 
            xytext=(params[idx_base]+0.1, map50[idx_base]+0.3),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=2.0, ls='--'),
            zorder=3)

ax.text((params[idx_ours] + params[idx_base])/2 - 0.7, 
        (map50[idx_ours] + map50[idx_base])/2 + 0.3, 
        '+3.9% mAP', color='#d62728', fontweight='bold', fontsize=12,
        rotation=50) 

# ================= 6. 学术级“气泡大小图例” (🌟 绝杀优化：终极留白与非重叠) =================
legend_gflops = [15, 25, 35] 
legend_sizes = [g * size_multiplier for g in legend_gflops]

for g_val, s_val in zip(legend_gflops, legend_sizes):
    # 画空心圆作为图例项
    ax.scatter([], [], s=s_val, c='none', edgecolor='gray', linewidth=1.5, label=f'{g_val} GFLOPs')

# 🌟 核心修复区：精准调校留白与间距，彻底分离大圆圈！
legend = ax.legend(loc='lower right', title='Computation Cost\n(Bubble Size)', 
                   fontsize=10, title_fontsize=11, framealpha=0.9, edgecolor='black', 
                   # --- 🗡️ 兵器微调参数 ---
                   handlelength=4.0,   # ⬅️ 致命修复1：拉长Matplotlib为每一个圆圈预留的水平空间。这才是彻底分离圆圈的钥匙！
                   labelspacing=3.5,   # ⬅️ 致命修复2：大幅增加行距，哪怕框变长，也绝不让圆圈打架。从2.5拉到3.5！
                   borderpad=2.2,      # ⬅️ 致命修复3：增加图例框内部四周的留白，不仅不粘连，还要显得大气通透。从1.2拉到2.2！
                   handletextpad=1.5)  # 连同圆圈和旁边的文字稍微隔开一点

# 调整 legend 里气泡和文字的颜色
for handle in legend.legend_handles:
    handle.set_color('gray')

# ================= 7. 完善坐标轴 =================
ax.set_xlabel('Number of Parameters (M)', fontsize=14, fontweight='bold', labelpad=10)
ax.set_ylabel('mAP@50 (%)', fontsize=14, fontweight='bold', labelpad=10)

ax.set_xlim(6.5, 12.0)
ax.set_ylim(28.0, 34.5)
ax.tick_params(axis='both', which='major', labelsize=12)

plt.tight_layout()

# ================= 8. 导出为顶刊必备的 PDF 矢量图 =================
# 文件名加个 "Perfect" 以示绝杀
save_path = "Figure1_3D_Bubble_Chart_Perfect.pdf"
plt.savefig(save_path, format='pdf', bbox_inches='tight')
print(f"✅ 报告主公！ Bug 已斩杀，终极优雅版气泡图已生成：{save_path}")
print("👉 快来看看这次是不是顺眼多了！")