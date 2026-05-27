# 地铁短时客流预测系统

基于深度学习的地铁短时客流预测，支持多种时空预测模型。

## 项目结构

```
z0404/
├── config.py              # 配置文件
├── data_preprocessing.py  # 数据预处理
├── train.py               # LSTM/ST-LSTM/Transformer 训练
├── train_stgcn.py         # ST-GCN 训练
├── train_astgcn.py        # AST-GCN 训练
├── visualize.py           # 结果可视化
├── models/                # 模型定义
│   ├── lstm_model.py
│   ├── stlstm_model.py
│   ├── transformer_model.py
│   ├── stgcn_model.py
│   └── astgcn_model.py
├── figures/               # 训练过程图
├── newfigures/            # 预测结果图
└── results/               # 评估结果
```

## 环境要求

- Python 3.8+
- PyTorch 1.10+
- NumPy, Pandas, Matplotlib, tqdm

```bash
pip install torch numpy pandas matplotlib tqdm
```

## 快速开始

### 1. 数据预处理

```bash
python data_preprocessing.py
```

将原始客流数据和天气数据转换为模型输入格式，生成 `processed_data/` 目录。

### 2. 训练模型

```bash
# LSTM
python train.py --model lstm

# ST-LSTM (时空LSTM)
python train.py --model stlstm

# Transformer
python train.py --model transformer

# ST-GCN (时空图卷积网络)
python train_stgcn.py

# AST-GCN (自适应时空图卷积网络)
python train_astgcn.py
```

### 3. 查看结果

训练完成后：
- 模型权重保存在 `results/` 目录
- 训练损失曲线保存在 `figures/` 目录
- 各站点预测对比图保存在 `newfigures/` 目录

## 数据说明

- **站点数量**: 81个地铁站点
- **时间粒度**: 10分钟
- **预测目标**: 未来1小时（6个时间步）的进站/出站客流
- **输入特征**: 客流 + 时间周期编码 + 天气特征（共10维）

## 模型对比

| 模型 | MAE | RMSE | 特点 |
|------|-----|------|------|
| LSTM | 42.21 | 81.13 | 基础时序模型 |
| ST-LSTM | 24.16 | 44.94 | 时空注意力机制 |
| Transformer | 24.63 | 45.38 | 时空Transformer |
| ST-GCN | - | - | 图卷积+时间卷积 |
| AST-GCN | - | - | 自适应图学习 |

## 配置修改

编辑 `config.py` 可调整：
- 训练轮数、学习率、批大小
- 模型隐藏层维度
- 历史序列长度和预测长度
