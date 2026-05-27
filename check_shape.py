import numpy as np
import os

# 查看LSTM预测文件
lstm_pred = np.load('results/lstm_predictions.npy')
lstm_target = np.load('results/lstm_targets.npy')

print(f"LSTM预测形状: {lstm_pred.shape}")
print(f"LSTM目标形状: {lstm_target.shape}")

# 查看STLSTM预测文件
stlstm_pred = np.load('results/stlstm/stlstm_predictions.npy')
stlstm_target = np.load('results/stlstm/stlstm_targets.npy')

print(f"\nSTLSTM预测形状: {stlstm_pred.shape}")
print(f"STLSTM目标形状: {stlstm_target.shape}")

# 查看处理后的数据
x_train = np.load('processed_data/X_train.npy')
y_train = np.load('processed_data/Y_train.npy')

print(f"\n训练数据X形状: {x_train.shape}")
print(f"训练数据Y形状: {y_train.shape}")
