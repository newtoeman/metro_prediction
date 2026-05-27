"""
绘制Transformer、ST-GCN、AST-GCN三个模型的架构图
符合学术规范，黑白简约风格，详细版
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9


def draw_box(ax, x, y, w, h, text, fontsize=9, bold=False, center=True, 
             fill=False, edgecolor='black', linewidth=1.0, linestyle='-', facecolor='white'):
    """绘制矩形框"""
    if center:
        x = x - w / 2
        y = y - h / 2
    
    rect = Rectangle((x, y), w, h, fill=fill, edgecolor=edgecolor, 
                     linewidth=linewidth, linestyle=linestyle, facecolor=facecolor)
    ax.add_patch(rect)
    
    if text:
        if isinstance(text, list):
            for i, line in enumerate(text):
                ax.text(x + w/2, y + h/2 + (len(text)-1)/2*0.15 - i*0.15, line, 
                       ha='center', va='center', fontsize=fontsize, 
                       fontweight='bold' if bold else 'normal')
        else:
            ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
                   fontsize=fontsize, fontweight='bold' if bold else 'normal')


def draw_dashed_box(ax, x, y, w, h, label='', label_pos='left', fontsize=8):
    """绘制虚线框（表示层级）"""
    rect = Rectangle((x, y), w, h, fill=False, edgecolor='black', 
                     linewidth=1.0, linestyle='--')
    ax.add_patch(rect)
    
    if label:
        if label_pos == 'left':
            ax.text(x - 0.12, y + h/2, label, ha='right', va='center', 
                   fontsize=fontsize, fontweight='bold', rotation=90)
        elif label_pos == 'top':
            ax.text(x + w/2, y + h + 0.12, label, ha='center', va='bottom', 
                   fontsize=fontsize, fontweight='bold')


def draw_arrow(ax, x1, y1, x2, y2, style='->', linewidth=0.8, color='black'):
    """绘制箭头"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, 
                           linewidth=linewidth, color=color, 
                           mutation_scale=10)
    ax.add_patch(arrow)


def draw_transformer_architecture():
    """绘制Transformer模型架构图 - 详细学术版"""
    fig, ax = plt.subplots(figsize=(11, 16))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 20)
    ax.axis('off')
    
    # 标题
    ax.text(6.5, 19.5, 'Transformer模型架构', ha='center', va='center', 
           fontsize=14, fontweight='bold')
    
    # ==================== 输入层 ====================
    draw_dashed_box(ax, 1, 17.5, 11, 1.8, '输入层', 'left')
    draw_box(ax, 6.5, 18.8, 5, 0.5, '客流特征 (进站, 出站) + 时间特征', fontsize=8)
    draw_box(ax, 6.5, 18, 4, 0.5, '输入投影层 Linear(6, d_model)', fontsize=8)
    draw_arrow(ax, 6.5, 18.55, 6.5, 18.25)
    
    # ==================== 特征增强 ====================
    draw_dashed_box(ax, 1, 15.5, 11, 1.8, '特征增强', 'left')
    
    # 站点嵌入
    draw_box(ax, 3, 16.8, 3, 0.5, '站点嵌入 StationEmbedding', fontsize=8)
    draw_arrow(ax, 6.5, 17.75, 4.5, 17, style='->')
    draw_arrow(ax, 3, 16.55, 4.5, 16.55, style='->')
    
    # 位置编码
    draw_box(ax, 7, 16.8, 3.5, 0.5, '位置编码 PositionalEncoding', fontsize=8)
    draw_arrow(ax, 4.5, 16.8, 5.25, 16.8, style='->')
    
    # ==================== 时间Transformer编码器 ====================
    draw_dashed_box(ax, 1, 11.5, 11, 3.8, '时间Transformer编码器', 'left')
    
    # 对每个站点独立进行时间编码
    for i in range(4):
        x_pos = 2.5 + i * 2.5
        draw_box(ax, x_pos, 14.5, 2, 0.45, f'站点{i+1}', fontsize=8)
        draw_box(ax, x_pos, 13.7, 2, 0.45, f'站点{i+1}', fontsize=8)
        draw_box(ax, x_pos, 12.8, 2, 0.6, 'Temporal\nTransformer', fontsize=7)
        draw_box(ax, x_pos, 12, 2, 0.4, 'LayerNorm', fontsize=7)
        
        draw_arrow(ax, x_pos, 14.25, x_pos, 13.95)
        draw_arrow(ax, x_pos, 13.45, x_pos, 13.1)
        draw_arrow(ax, x_pos, 12.5, x_pos, 12.2)
        draw_arrow(ax, 7, 16.55, x_pos, 14.75, style='->')
    
    ax.text(11, 13.2, '...', ha='center', va='center', fontsize=12)
    
    # 取最后时间步
    draw_box(ax, 6.5, 10.8, 4, 0.45, '取最后时间步特征', fontsize=8)
    for i in range(4):
        x_pos = 2.5 + i * 2.5
        draw_arrow(ax, x_pos, 11.8, 6.5 - (3-i)*0.8, 11.05, style='->')
    
    # ==================== 空间Transformer编码器 ====================
    draw_dashed_box(ax, 1, 9, 11, 1.6, '空间Transformer编码器', 'left')
    draw_box(ax, 6.5, 9.8, 4.5, 0.5, 'Spatial Transformer Encoder', fontsize=8)
    draw_box(ax, 6.5, 9.2, 3, 0.4, 'LayerNorm + 残差连接', fontsize=7)
    draw_arrow(ax, 6.5, 10.55, 6.5, 10.05)
    draw_arrow(ax, 6.5, 9.55, 6.5, 9.4)
    
    # ==================== 外部特征融合 ====================
    draw_dashed_box(ax, 1, 7.2, 11, 1.6, '外部特征融合', 'left')
    draw_box(ax, 3, 8.2, 3, 0.45, '外部特征 (气象等)', fontsize=8)
    draw_box(ax, 7.5, 8.2, 3.5, 0.45, '门控融合 GatedFusion', fontsize=8)
    draw_arrow(ax, 6.5, 9, 6.5, 8.45, style='->')
    draw_arrow(ax, 4.5, 8.2, 5.75, 8.2, style='->')
    
    # ==================== 预测层 ====================
    draw_dashed_box(ax, 1, 4, 11, 3, '预测层', 'left')
    draw_box(ax, 6.5, 6.3, 5, 0.45, '共享预测层 SharedPredictionLayer', fontsize=8)
    draw_box(ax, 6.5, 5.6, 3.5, 0.4, 'Linear(d_model, d_model*2)', fontsize=7)
    draw_box(ax, 6.5, 5.1, 3.5, 0.4, 'Linear(d_model*2, d_model)', fontsize=7)
    draw_box(ax, 6.5, 4.6, 3.5, 0.4, 'Linear(d_model, 2) + Softplus', fontsize=7)
    
    draw_arrow(ax, 6.5, 7.95, 6.5, 6.55, style='->')
    draw_arrow(ax, 6.5, 6.05, 6.5, 5.8)
    draw_arrow(ax, 6.5, 5.35, 6.5, 5.3)
    draw_arrow(ax, 6.5, 4.85, 6.5, 4.8)
    
    # 多步预测循环
    ax.annotate('', xy=(9, 5.6), xytext=(10.5, 5.6), 
               arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.annotate('', xy=(10.5, 6.3), xytext=(9, 6.3), 
               arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.text(10.8, 5.95, 'pred_len=6', ha='left', va='center', fontsize=7, rotation=90)
    
    # ==================== 输出 ====================
    draw_box(ax, 6.5, 2.8, 5, 0.5, '输出: (batch, pred_len, num_stations, 2)', fontsize=8)
    draw_arrow(ax, 6.5, 4.35, 6.5, 3.05)
    
    # 图例
    ax.text(1, 1.5, '注: d_model=128, nhead=8, num_encoder_layers=3', 
           fontsize=7, style='italic')
    
    plt.tight_layout()
    plt.savefig('figures/transformer_architecture.png', dpi=300, bbox_inches='tight', 
                facecolor='white')
    plt.close()
    print("Transformer架构图已保存")


def draw_stgcn_architecture():
    """绘制ST-GCN模型架构图 - 详细学术版"""
    fig, ax = plt.subplots(figsize=(11, 18))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 22)
    ax.axis('off')
    
    # 标题
    ax.text(6.5, 21.5, 'ST-GCN (Spatio-Temporal Graph Convolutional Network) 模型架构', 
           ha='center', va='center', fontsize=14, fontweight='bold')
    
    # ==================== 输入层 ====================
    draw_dashed_box(ax, 1, 19.5, 11, 1.8, '输入层', 'left')
    draw_box(ax, 6.5, 20.8, 4.5, 0.45, '客流特征 (进站, 出站)', fontsize=8)
    draw_box(ax, 6.5, 20, 4.5, 0.45, '输入投影 Linear(2, hidden_channels[0])', fontsize=8)
    draw_arrow(ax, 6.5, 20.55, 6.5, 20.25)
    
    # 邻接矩阵
    draw_box(ax, 11, 18.5, 1.8, 0.8, ['邻接矩阵', 'A (归一化)'], fontsize=8)
    
    # ==================== ST-Block 1 (详细) ====================
    draw_dashed_box(ax, 1, 15.5, 11, 3.8, 'ST-Block 1', 'left')
    
    # Temporal Conv 1
    draw_box(ax, 3, 18.5, 2.5, 0.5, 'Temporal Conv', fontsize=8)
    draw_box(ax, 3, 18, 2.5, 0.35, '(因果卷积, dilation=1)', fontsize=7)
    draw_arrow(ax, 6.5, 19.75, 4.2, 18.75, style='->')
    
    # ReLU 1
    draw_box(ax, 6, 18.5, 1.5, 0.4, 'ReLU', fontsize=8)
    draw_arrow(ax, 4.25, 18.5, 5.25, 18.5, style='->')
    
    # Graph Conv
    draw_box(ax, 6, 17.7, 2.5, 0.5, 'Graph Conv', fontsize=8)
    draw_box(ax, 6, 17.2, 2.5, 0.35, '(GCN, 利用邻接矩阵)', fontsize=7)
    draw_arrow(ax, 6, 18.3, 6, 17.95)
    draw_arrow(ax, 10.1, 18.5, 7.3, 17.95, style='->')
    
    # ReLU 2
    draw_box(ax, 9, 18.5, 1.5, 0.4, 'ReLU', fontsize=8)
    draw_arrow(ax, 7.3, 17.45, 8.2, 18.5, style='->')
    
    # Temporal Conv 2
    draw_box(ax, 9, 17.7, 2.5, 0.5, 'Temporal Conv', fontsize=8)
    draw_box(ax, 9, 17.2, 2.5, 0.35, '(因果卷积, dilation=1)', fontsize=7)
    draw_arrow(ax, 9, 18.3, 9, 17.95)
    
    # BatchNorm + Dropout
    draw_box(ax, 6.5, 16.5, 3.5, 0.4, 'BatchNorm2d + Dropout', fontsize=7)
    draw_arrow(ax, 9, 16.95, 7.5, 16.7, style='->')
    
    # ReLU (残差后)
    draw_box(ax, 6.5, 16, 2, 0.35, 'ReLU', fontsize=8)
    draw_arrow(ax, 6.5, 16.3, 6.5, 16.18)
    
    # 残差连接
    draw_box(ax, 2, 16.5, 2, 0.4, '残差连接', fontsize=7)
    draw_arrow(ax, 6.5, 19.75, 3, 19, style='->')
    draw_arrow(ax, 3, 19, 3, 16.7, style='->')
    draw_arrow(ax, 3, 16.5, 5.5, 16.5, style='->')
    
    # ==================== ST-Block 2 ====================
    draw_dashed_box(ax, 1, 13, 11, 2.3, 'ST-Block 2', 'left')
    draw_box(ax, 6.5, 14.5, 2.5, 0.4, 'Temporal Conv', fontsize=8)
    draw_box(ax, 6.5, 14.05, 2.5, 0.35, '(dilation=2)', fontsize=7)
    draw_box(ax, 6.5, 13.6, 2.5, 0.4, 'Graph Conv', fontsize=8)
    draw_box(ax, 6.5, 13.15, 2.5, 0.4, 'Temporal Conv', fontsize=8)
    
    draw_arrow(ax, 6.5, 15.25, 6.5, 14.7)
    draw_arrow(ax, 6.5, 14.3, 6.5, 13.8)
    draw_arrow(ax, 6.5, 13.4, 6.5, 13.35, style='->')
    draw_arrow(ax, 10.1, 14.3, 7.8, 14.3, style='->')
    draw_box(ax, 2, 14.05, 2, 0.4, '残差连接', fontsize=7)
    
    # ==================== ST-Block 3 ====================
    draw_dashed_box(ax, 1, 11, 11, 1.8, 'ST-Block 3', 'left')
    draw_box(ax, 6.5, 12.2, 2.5, 0.4, 'Temporal Conv', fontsize=8)
    draw_box(ax, 6.5, 11.75, 2.5, 0.35, '(dilation=4)', fontsize=7)
    draw_box(ax, 6.5, 11.3, 2.5, 0.4, 'Graph Conv', fontsize=8)
    
    draw_arrow(ax, 6.5, 12.75, 6.5, 12.4)
    draw_arrow(ax, 6.5, 12, 6.5, 11.5)
    draw_arrow(ax, 10.1, 12, 7.8, 12, style='->')
    draw_box(ax, 2, 12, 2, 0.4, '残差连接', fontsize=7)
    
    # ==================== 编码器输出 ====================
    draw_box(ax, 6.5, 10.2, 4.5, 0.45, '取最后时间步特征 (batch, num_nodes, hidden)', fontsize=8)
    draw_arrow(ax, 6.5, 11.1, 6.5, 10.45)
    
    # ==================== 外部特征融合 ====================
    draw_dashed_box(ax, 1, 9, 11, 1, '外部特征融合', 'left')
    draw_box(ax, 3, 9.5, 2.5, 0.4, '外部特征', fontsize=8)
    draw_box(ax, 7.5, 9.5, 3.5, 0.4, '门控融合 ExternalFusion', fontsize=8)
    draw_arrow(ax, 6.5, 9.95, 6.5, 9.7, style='->')
    draw_arrow(ax, 4.25, 9.5, 5.75, 9.5, style='->')
    
    # ==================== 解码器 ====================
    draw_dashed_box(ax, 1, 3.5, 11, 5.3, '解码器 (自回归GRU)', 'left')
    
    # GRU
    draw_box(ax, 6.5, 7.8, 3, 0.45, 'GRU (2层, hidden_size)', fontsize=8)
    draw_arrow(ax, 6.5, 8.75, 6.5, 8.05)
    
    # 全连接层
    draw_box(ax, 6.5, 7.1, 3, 0.4, 'Linear(hidden, hidden)', fontsize=7)
    draw_box(ax, 6.5, 6.6, 3, 0.4, 'ReLU + Dropout', fontsize=7)
    draw_box(ax, 6.5, 6.1, 3, 0.4, 'Linear(hidden, 2)', fontsize=7)
    
    draw_arrow(ax, 6.5, 7.55, 6.5, 7.3)
    draw_arrow(ax, 6.5, 6.85, 6.5, 6.8)
    draw_arrow(ax, 6.5, 6.35, 6.5, 6.3)
    
    # 自回归循环
    ax.annotate('', xy=(8.5, 6.6), xytext=(10, 6.6), 
               arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.annotate('', xy=(10, 7.8), xytext=(8.5, 7.8), 
               arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.text(10.3, 7.2, '自回归', ha='left', va='center', fontsize=7, rotation=90)
    ax.text(10.3, 6.6, 'pred_len=6', ha='left', va='center', fontsize=7, rotation=90)
    
    # ==================== 输出 ====================
    draw_box(ax, 6.5, 2.3, 5.5, 0.5, '输出: (batch, pred_len, num_stations, 2)', fontsize=8)
    draw_arrow(ax, 6.5, 5.85, 6.5, 2.55)
    
    # 图例
    ax.text(1, 1, '注: hidden_channels=[64, 64, 128], kernel_size=3, 因果卷积保证时序因果性', 
           fontsize=7, style='italic')
    
    plt.tight_layout()
    plt.savefig('figures/stgcn_architecture.png', dpi=300, bbox_inches='tight', 
                facecolor='white')
    plt.close()
    print("ST-GCN架构图已保存")


def draw_astgcn_architecture():
    """绘制AST-GCN模型架构图 - 详细学术版"""
    fig, ax = plt.subplots(figsize=(13, 20))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 24)
    ax.axis('off')
    
    # 标题
    ax.text(7.5, 23.5, 'AST-GCN (Adaptive Spatio-Temporal Graph Convolutional Network) 模型架构', 
           ha='center', va='center', fontsize=14, fontweight='bold')
    
    # ==================== 输入层 ====================
    draw_dashed_box(ax, 1, 21.5, 13, 1.8, '输入层', 'left')
    draw_box(ax, 7.5, 22.8, 5, 0.45, '客流特征 + 外部特征 (共10维)', fontsize=8)
    draw_box(ax, 7.5, 22, 5.5, 0.45, '输入投影 Linear + LayerNorm + ReLU + Dropout', fontsize=8)
    draw_arrow(ax, 7.5, 22.55, 7.5, 22.25)
    
    # ==================== 自适应图学习模块 ====================
    draw_box(ax, 13, 20, 1.8, 1.2, ['自适应', '图学习'], fontsize=8)
    draw_box(ax, 13, 19, 1.8, 0.4, 'A_adaptive', fontsize=8)
    draw_arrow(ax, 13, 19.7, 13, 19.2)
    
    draw_box(ax, 13, 18.3, 1.8, 0.4, 'A_predefined', fontsize=8)
    draw_arrow(ax, 13, 18.8, 13, 18.5)
    
    # ==================== Encoder Layer 1 (详细) ====================
    draw_dashed_box(ax, 1, 17, 13, 4.3, 'Encoder Layer 1', 'left')
    
    # Mixed Graph Conv
    draw_box(ax, 4, 20.5, 3, 0.5, '混合图卷积', fontsize=8)
    draw_box(ax, 4, 20, 3, 0.35, 'Mixed GCN', fontsize=7)
    draw_arrow(ax, 7.5, 21.75, 5.5, 20.75, style='->')
    draw_arrow(ax, 12.1, 20.3, 5.5, 20.3, style='->')
    draw_arrow(ax, 12.1, 19.6, 5.5, 19.6, style='->')
    
    # ReLU
    draw_box(ax, 8, 20.5, 1.5, 0.4, 'ReLU', fontsize=8)
    draw_arrow(ax, 5.5, 20.5, 7.25, 20.5, style='->')
    
    # Temporal Attention
    draw_box(ax, 8, 19.6, 4, 0.5, '时间注意力 Temporal Attention', fontsize=8)
    draw_arrow(ax, 8, 20.3, 8, 19.85)
    
    # Multi-Head细节
    draw_box(ax, 8, 19, 4, 0.35, 'Multi-Head Self-Attention (4 heads)', fontsize=7)
    draw_arrow(ax, 8, 19.4, 8, 19.18)
    
    # LayerNorm
    draw_box(ax, 8, 18.4, 2.5, 0.35, 'LayerNorm', fontsize=7)
    draw_arrow(ax, 8, 18.8, 8, 18.58)
    
    # 全局聚合
    draw_box(ax, 8, 17.8, 3, 0.35, '全局加权聚合', fontsize=7)
    draw_arrow(ax, 8, 18.2, 8, 17.98)
    
    # ==================== Encoder Layer 2 ====================
    draw_dashed_box(ax, 1, 14.5, 13, 2.3, 'Encoder Layer 2', 'left')
    draw_box(ax, 4, 16, 3, 0.45, '混合图卷积', fontsize=8)
    draw_box(ax, 4, 15.55, 3, 0.35, 'Mixed GCN', fontsize=7)
    draw_box(ax, 8, 16, 4, 0.45, '时间注意力', fontsize=8)
    draw_box(ax, 8, 15.55, 4, 0.35, 'Temporal Attention', fontsize=7)
    draw_box(ax, 8, 15.1, 2.5, 0.35, 'LayerNorm', fontsize=7)
    
    draw_arrow(ax, 8, 17.6, 5.5, 16.25, style='->')
    draw_arrow(ax, 5.5, 16, 7.25, 16, style='->')
    draw_arrow(ax, 8, 15.8, 8, 15.75)
    draw_arrow(ax, 8, 15.35, 8, 15.3)
    draw_arrow(ax, 12.1, 16.3, 5.5, 16.3, style='->')
    draw_arrow(ax, 12.1, 15.8, 5.5, 15.8, style='->')
    
    # ==================== Encoder Layer 3 ====================
    draw_dashed_box(ax, 1, 12.5, 13, 1.8, 'Encoder Layer 3', 'left')
    draw_box(ax, 4, 13.7, 3, 0.45, '混合图卷积', fontsize=8)
    draw_box(ax, 4, 13.25, 3, 0.35, 'Mixed GCN', fontsize=7)
    draw_box(ax, 8, 13.7, 4, 0.45, '时间注意力', fontsize=8)
    draw_box(ax, 8, 13.25, 4, 0.35, 'Temporal Attention', fontsize=7)
    
    draw_arrow(ax, 8, 14.9, 5.5, 13.95, style='->')
    draw_arrow(ax, 5.5, 13.7, 7.25, 13.7, style='->')
    draw_arrow(ax, 12.1, 14, 5.5, 14, style='->')
    draw_arrow(ax, 12.1, 13.5, 5.5, 13.5, style='->')
    
    # ==================== 时间特征融合 ====================
    draw_dashed_box(ax, 1, 10.8, 13, 1.5, '时间特征融合', 'left')
    draw_box(ax, 7.5, 11.8, 5.5, 0.45, '拼接各层输出 + Linear + LayerNorm + ReLU', fontsize=8)
    draw_arrow(ax, 8, 13.05, 7.5, 12.05, style='->')
    draw_arrow(ax, 8, 12.1, 7.5, 12.05, style='->')
    draw_arrow(ax, 8, 11.15, 7.5, 12.05, style='->')
    
    # ==================== 外部特征融合 ====================
    draw_dashed_box(ax, 1, 9.5, 13, 1.1, '外部特征融合', 'left')
    draw_box(ax, 3.5, 10.05, 2.5, 0.4, '外部特征', fontsize=8)
    draw_box(ax, 8, 10.05, 3.5, 0.4, '门控融合 GatedFusion', fontsize=8)
    draw_arrow(ax, 7.5, 11.55, 7.5, 10.3, style='->')
    draw_arrow(ax, 4.75, 10.05, 6.25, 10.05, style='->')
    
    # ==================== 空间感知解码器 ====================
    draw_dashed_box(ax, 1, 3, 13, 6.3, '空间感知解码器 (Spatial-Aware Decoder)', 'left')
    
    # GRU Cell
    draw_box(ax, 5, 8.2, 2.5, 0.45, 'GRU Cell', fontsize=8)
    draw_arrow(ax, 7.5, 9.25, 6.25, 8.45, style='->')
    
    # Graph Conv in decoder
    draw_box(ax, 9.5, 8.2, 3, 0.45, '图卷积 (空间传播)', fontsize=8)
    draw_box(ax, 9.5, 7.75, 3, 0.35, 'Mixed GCN', fontsize=7)
    draw_arrow(ax, 6.25, 8.2, 8, 8.2, style='->')
    draw_arrow(ax, 12.1, 16.3, 11, 8.45, style='->')
    draw_arrow(ax, 12.1, 15.8, 11, 8.2, style='->')
    
    # ReLU
    draw_box(ax, 9.5, 7.3, 1.5, 0.35, 'ReLU', fontsize=7)
    draw_arrow(ax, 9.5, 7.55, 9.5, 7.48)
    
    # 残差连接
    draw_box(ax, 7.5, 7.3, 1.5, 0.35, '残差连接', fontsize=7)
    draw_arrow(ax, 9.5, 7.1, 8.25, 7.3, style='->')
    draw_arrow(ax, 6.25, 7.95, 6.75, 7.3, style='->')
    draw_arrow(ax, 6.75, 7.3, 7.5, 7.3, style='->')
    
    # LayerNorm
    draw_box(ax, 7.5, 6.6, 2.5, 0.35, 'LayerNorm', fontsize=7)
    draw_arrow(ax, 7.5, 7.1, 7.5, 6.78)
    
    # Output FC
    draw_box(ax, 7.5, 5.9, 3, 0.4, 'Linear(hidden, hidden)', fontsize=7)
    draw_box(ax, 7.5, 5.4, 3, 0.35, 'ReLU + Dropout', fontsize=7)
    draw_box(ax, 7.5, 4.9, 3, 0.4, 'Linear(hidden, 2)', fontsize=7)
    
    draw_arrow(ax, 7.5, 6.4, 7.5, 6.1)
    draw_arrow(ax, 7.5, 5.65, 7.5, 5.58)
    draw_arrow(ax, 7.5, 5.15, 7.5, 5.1)
    
    # 自回归循环
    ax.annotate('', xy=(10.5, 5.4), xytext=(12, 5.4), 
               arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.annotate('', xy=(12, 8.2), xytext=(10.5, 8.2), 
               arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.text(12.3, 6.8, '自回归', ha='left', va='center', fontsize=7, rotation=90)
    ax.text(12.3, 5.4, 'pred_len=6', ha='left', va='center', fontsize=7, rotation=90)
    
    # ==================== 输出 ====================
    draw_box(ax, 7.5, 2, 5.5, 0.5, '输出: (batch, pred_len, num_stations, 2)', fontsize=8)
    draw_arrow(ax, 7.5, 4.65, 7.5, 2.25)
    
    # 图例
    ax.text(1, 0.8, '注: hidden_channels=[128, 128, 256, 256], Mixed GCN = GCN(A_predefined) + GCN(A_adaptive)', 
           fontsize=7, style='italic')
    
    plt.tight_layout()
    plt.savefig('figures/astgcn_architecture.png', dpi=300, bbox_inches='tight', 
                facecolor='white')
    plt.close()
    print("AST-GCN架构图已保存")


if __name__ == '__main__':
    import os
    os.makedirs('figures', exist_ok=True)
    
    draw_transformer_architecture()
    draw_stgcn_architecture()
    draw_astgcn_architecture()
    
    print("\n所有架构图已生成完毕！")
