import json
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

# ==========================================
# 1. 设置中文字体，防止中文显示为方块
# ==========================================
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'WenQuanYi Micro Hei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False # 正常显示负号

# ==========================================
# 2. 读取数据函数
# ==========================================
def load_data(file_path):
    if not os.path.exists(file_path):
        print(f"警告: 找不到文件 {file_path}，请确保路径正确。")
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# 文件路径 (根据您的实际路径进行修改)
file_no_crypto = '/home/guanghui/LLM_test/benchmark_metrics.json'
file_with_crypto = '/home/guanghui/LLM_test/benchmark_metrics_1.json'

data_no_crypto = load_data(file_no_crypto)
data_with_crypto = load_data(file_with_crypto)

# ==========================================
# 3. 解析数据 (假设两个数据的并发量X轴是对齐的)
# ==========================================
if data_no_crypto and data_with_crypto:
    x_rps = [item["request_rate_rps"] for item in data_no_crypto]
    
    # 不含加解密 (benchmark_metrics.json)
    tps_no_crypto = [item["tps_tok_per_sec"] for item in data_no_crypto]
    ttft_no_crypto = [item["mean_ttft_ms"] for item in data_no_crypto]
    
    # 含加解密 (benchmark_metrics_1.json)
    tps_with_crypto = [item["tps_tok_per_sec"] for item in data_with_crypto]
    ttft_with_crypto = [item["mean_ttft_ms"] for item in data_with_crypto]
else:
    # 仅作演示：如果找不到文件，使用您提供的样本数据
    print("使用样本数据进行绘图演示...")
    x_rps = list(range(1, 21))
    tps_no_crypto = [125.77, 178.81, 191.67, 191.16, 195.55, 193.53, 194.67, 195.69, 194.07, 194.64, 195.69, 196.41, 193.29, 195.93, 192.19, 193.93, 197.45, 194.01, 195.62, 195.31]
    ttft_no_crypto = [213.53, 169.13, 174.25, 174.05, 172.87, 174.15, 179.81, 181.08, 174.47, 176.69, 175.84, 170.76, 171.16, 176.39, 176.37, 171.89, 174.78, 182.03, 179.01, 171.6]
    
    tps_with_crypto = [val * 0.95 for val in tps_no_crypto]
    ttft_with_crypto = [val * 1.1 for val in ttft_no_crypto]

# ==========================================
# 4. 开始绘图
# ==========================================
fig, ax1 = plt.subplots(figsize=(12, 7))

# 绘制左侧Y轴数据 (TPS - 越大越好)
color_tps_no = 'darkred'
color_tps_with = 'lightgreen'

line1, = ax1.plot(x_rps, tps_no_crypto, marker='o', markersize=5, color=color_tps_no, label='RTX 4080 无加解密组件 TPS[Token/s]')
line2, = ax1.plot(x_rps, tps_with_crypto, marker='o', markersize=5, color=color_tps_with, label='RTX 4080 有加解密组件 TPS[Token/s]')

ax1.set_xlabel('并发量', fontsize=12)
ax1.set_ylabel('TPS[Token/s] (越大越好)', fontsize=12)
ax1.set_xticks(x_rps)
ax1.grid(True, axis='y', linestyle='--', alpha=0.5)

# 实例化第二个共享X轴的Y轴 (TTFT - 越小越好)
ax2 = ax1.twinx()  
color_ttft_no = 'chocolate'
color_ttft_with = 'darkgreen'

line3, = ax2.plot(x_rps, ttft_no_crypto, marker='s', markersize=5, color=color_ttft_no, label='RTX 4080 无加解密组件 TTFT[ms]')
line4, = ax2.plot(x_rps, ttft_with_crypto, marker='o', markersize=5, color=color_ttft_with, label='RTX 4080 有加解密组件 TTFT[ms]')

ax2.set_ylabel('TTFT[ms] (越小越好)', fontsize=12)

# ==========================================
# 5. 图例与标注
# ==========================================
# 合并两个坐标轴的图例并放在下方
lines = [line1, line3, line4, line2]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)

# 添加标题
plt.title('RTX 4080 聊天模型性能对比', fontsize=16, pad=20)

# 在图表左上角绘制数据对比文本框
index_10 = 9 # 并发量为10对应的索引
if len(x_rps) > index_10:
    text_str = (
        f"并发量=10         无加解密组件       有加解密组件\n"
        f"TPS               {tps_no_crypto[index_10]:.1f}              {tps_with_crypto[index_10]:.1f}\n"
        f"TTFT[ms]          {ttft_no_crypto[index_10]:.1f}             {ttft_with_crypto[index_10]:.1f}"
    )
    ax1.text(0.05, 0.95, text_str, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

# 调整布局以适应下方的图例
plt.tight_layout()
plt.subplots_adjust(bottom=0.2)

# 保存图片
plt.savefig('benchmark_plot.png', dpi=300)
print("图表已保存为 benchmark_plot.png")