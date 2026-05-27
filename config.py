"""
地铁短时客流预测 - 配置文件
包含所有模型和训练的超参数配置
"""

import os
import torch

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'dataset')
PROCESSED_DIR = os.path.join(BASE_DIR, 'processed_data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# 确保目录存在
for dir_path in [PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# ==================== 数据配置 ====================
# 地铁运营时间
OPERATING_START_HOUR = 6  # 6:00
OPERATING_END_HOUR = 23   # 23:00

# 时间步长配置
TIME_INTERVAL = 10  # 10分钟一个时间步
INTERVALS_PER_DAY = (OPERATING_END_HOUR - OPERATING_START_HOUR) * 60 // TIME_INTERVAL  # 102个时间步

# 站点数量
NUM_STATIONS = 81  # 站点ID 0-80

# 历史序列长度和预测长度
HISTORY_LENGTH = 12  # 使用过去12个时间步（2小时）
PREDICTION_LENGTH = 6  # 预测未来6个时间步（1小时）

# 数据集划分比例
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 训练日期范围 (2019-01-01 到 2019-01-25)
TRAIN_DATES = [f'2019-01-{day:02d}' for day in range(1, 26)]

# ==================== 特征配置 ====================
# 输入特征维度
# [进站客流, 出站客流, 日周期正弦, 日周期余弦, 周周期正弦, 周周期余弦, 温度, 降雨量, 降雪量, 风力编码]
NUM_FEATURES = 10

# ==================== 模型配置 ====================
# 设备配置
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# LSTM模型配置
LSTM_CONFIG = {
    'input_size': NUM_FEATURES,
    'hidden_size': 128,
    'num_layers': 2,
    'output_size': NUM_STATIONS * 2,  # 每个站点的进站和出站
    'dropout': 0.2,
    'bidirectional': False,
}

# ST-LSTM (时空LSTM) 配置 - 改进版带注意力机制
STLSTM_CONFIG = {
    'input_size': NUM_FEATURES,
    'hidden_size': 128,
    'num_layers': 2,
    'output_size': NUM_STATIONS * 2,
    'dropout': 0.2,
    'num_stations': NUM_STATIONS,
    'use_adj': True,  # 是否使用邻接矩阵
}

# Transformer配置
TRANSFORMER_CONFIG = {
    'input_size': NUM_FEATURES,
    'd_model': 128,
    'nhead': 8,
    'num_encoder_layers': 3,
    'num_decoder_layers': 3,
    'dim_feedforward': 512,
    'dropout': 0.1,
    'output_size': NUM_STATIONS * 2,
}

# ST-GCN (时空图卷积网络) 配置
STGCN_CONFIG = {
    'num_nodes': NUM_STATIONS,
    'in_channels': NUM_FEATURES,
    'out_channels': 2,  # 进站和出站
    'hidden_channels': [256, 256, 512, 512],  # 大幅增加模型容量
    'kernel_size': 3,
    'dropout': 0.2,
}

# ST-GCN 训练配置
STGCN_TRAIN_CONFIG = {
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
    'weight_decay': 1e-5,
    'early_stopping_patience': 20,
    'scheduler_factor': 0.5,
    'scheduler_patience': 8,
    'teacher_forcing_ratio': 0.5,
    'teacher_forcing_decay': 0.95,
}

# ==================== 训练配置 ====================
TRAIN_CONFIG = {
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
    'weight_decay': 1e-5,
    'early_stopping_patience': 15,
    'scheduler_factor': 0.5,
    'scheduler_patience': 5,
}

# ==================== 随机种子 ====================
RANDOM_SEED = 42


def get_config(model_name='lstm'):
    """
    获取指定模型的配置
    
    Args:
        model_name: 模型名称 ('lstm', 'stlstm', 'transformer', 'stgcn')
    
    Returns:
        模型配置字典
    """
    configs = {
        'lstm': LSTM_CONFIG,
        'stlstm': STLSTM_CONFIG,
        'transformer': TRANSFORMER_CONFIG,
        'stgcn': STGCN_CONFIG,
    }
    return configs.get(model_name.lower(), LSTM_CONFIG)


if __name__ == '__main__':
    print(f"Device: {DEVICE}")
    print(f"Intervals per day: {INTERVALS_PER_DAY}")
    print(f"History length: {HISTORY_LENGTH}")
    print(f"Prediction length: {PREDICTION_LENGTH}")
    print(f"Number of stations: {NUM_STATIONS}")
