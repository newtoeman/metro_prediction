import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

# ====================== 全局设置（已修复中文） ======================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文黑体，支持中文+学术合规
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300  # 高清导出

# 创建画布
fig, ax = plt.subplots(figsize=(10, 14))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis('off')

# 颜色方案（学术简约：深蓝主色 + 浅灰模块）
color_title = '#222222'
color_box = '#f0f0f0'
color_border = '#444444'
color_arrow = '#555555'
color_highlight = '#2E4A6E'

# ====================== 绘制函数（已修复） ======================
def draw_box(x1, y1, x2, y2, text_lines):
    rect = Rectangle((x1, y1), x2-x1, y2-y1, 
                     facecolor=color_box, edgecolor=color_border, linewidth=1)
    ax.add_patch(rect)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    if len(text_lines) == 1:
        ax.text(cx, cy, text_lines[0], ha='center', va='center', fontsize=9, color=color_title)
    else:
        total_height = 0.24 * (len(text_lines) - 1)
        start_y = cy + total_height / 2
        for i, line in enumerate(text_lines):
            ax.text(cx, start_y - i * 0.24, line, ha='center', va='center', fontsize=9, color=color_title)

def draw_arrow(x1, y1, x2, y2):
    arrow = FancyArrowPatch((x1, y1), (x2, y2), 
                            arrowstyle='->,head_width=0.15,head_length=0.2',
                            color=color_arrow, linewidth=1.2)
    ax.add_patch(arrow)

# ====================== 逐层绘制模型架构 ======================
# 1. 原始数据输入
draw_box(2, 12.5, 8, 13.5, [
    '杭州地铁客流时空特征矩阵数据',
    '(B×T×N×10)'
])
draw_arrow(5, 12.5, 5, 12.0)

# 2. 输入层
draw_box(2, 10.5, 8, 12.0, [
    '输入层',
    '输入投影层 Linear(10→128)  →  站点嵌入层 Embed(81,128)  →  正弦位置编码 PositionalEnc'
])
draw_arrow(5, 10.5, 5, 10.0)

# 3. 时间Transformer编码层
draw_box(1.5, 7.5, 8.5, 10.0, [
    '时间Transformer编码层',
    '(对每个站点独立处理 T 个时间步)',
    'MultiHeadAttention × 3层 (d_model=128, nhead=8, layers=3)',
    '[站点0] → [站点1] → … → [站点80]',
    '↓ 取最后时间步',
    '→ (B×N×128)'
])
draw_arrow(5, 7.5, 5, 7.0)

# 4. 空间Transformer编码层
draw_box(1.5, 5.0, 8.5, 7.0, [
    '空间Transformer编码层',
    '(处理 N 个站点间的空间关系)',
    'MultiHeadAttention × 1层 (d_model=128, nhead=8)',
    '+ 站点位置嵌入',
    '→ (B×N×128)'
])
draw_arrow(5, 5.0, 5, 4.5)

# 5. 特征融合与预测层
draw_box(1.5, 2.0, 8.5, 4.5, [
    '特征融合与预测层',
    '外部特征融合 MLP(132→128) → 共享预测层 MLP(256→2) → Softplus激活(保证非负输出)',
    '×6步自回归'
])
draw_arrow(5, 2.0, 5, 1.5)

# 6. 最终输出
draw_box(2.5, 0.2, 7.5, 1.5, [
    '预测地铁客流',
    '(B×6×N×2)',
    '进站 / 出站'
])

# ====================== 导出图片 ======================
plt.tight_layout()
plt.savefig('metro_transformer_architecture.pdf', dpi=300, bbox_inches='tight')
plt.savefig('metro_transformer_architecture.png', dpi=300, bbox_inches='tight')
plt.show()