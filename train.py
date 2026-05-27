"""
地铁短时客流预测 - 训练与测试模块
支持多模型: LSTM, ST-LSTM
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import json

import config
from models.lstm_model import create_model as create_lstm_model
from models.stlstm_model import create_stlstm_model
from models.transformer_model import create_transformer_model


class MetroDataset(Dataset):
    """地铁客流数据集"""
    
    def __init__(self, X, Y):
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=10, min_delta=0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class Trainer:
    """训练器类"""
    
    def __init__(self, model, train_loader, val_loader, config_dict, device, model_name='model'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.model_name = model_name
        
        self.epochs = config_dict['epochs']
        self.learning_rate = config_dict['learning_rate']
        self.weight_decay = config_dict['weight_decay']
        
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=config_dict.get('scheduler_factor', 0.5),
            patience=config_dict.get('scheduler_patience', 5)
        )
        
        self.early_stopping = EarlyStopping(
            patience=config_dict.get('early_stopping_patience', 15),
            mode='min'
        )
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_X, batch_Y in tqdm(self.train_loader, desc=f"Training {self.model_name}", leave=False):
            batch_X = batch_X.to(self.device)
            batch_Y = batch_Y.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(batch_X)
            
            loss = self.criterion(outputs, batch_Y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_Y in self.val_loader:
                batch_X = batch_X.to(self.device)
                batch_Y = batch_Y.to(self.device)
                
                outputs = self.model(batch_X)
                
                loss = self.criterion(outputs, batch_Y)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self):
        """完整训练流程"""
        print(f"\n开始训练 {self.model_name}... 设备: {self.device}")
        print(f"总epoch数: {self.epochs}")
        
        for epoch in range(self.epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            self.scheduler.step(val_loss)
            
            print(f"Epoch [{epoch+1}/{self.epochs}] "
                  f"Train Loss: {train_loss:.6f} "
                  f"Val Loss: {val_loss:.6f} "
                  f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                print(f"  -> 最佳模型已保存 (Val Loss: {val_loss:.6f})")
            
            if self.early_stopping(val_loss):
                print(f"\n早停触发! 在epoch {epoch+1}停止训练")
                break
        
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return self.train_losses, self.val_losses


class Tester:
    """测试器类"""
    
    def __init__(self, model, test_loader, device):
        self.model = model
        self.test_loader = test_loader
        self.device = device
    
    def test(self):
        """测试并计算指标"""
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_X, batch_Y in tqdm(self.test_loader, desc="Testing"):
                batch_X = batch_X.to(self.device)
                batch_Y = batch_Y.to(self.device)
                
                outputs = self.model(batch_X)
                
                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(batch_Y.cpu().numpy())
        
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        mae = np.mean(np.abs(predictions - targets))
        mse = np.mean((predictions - targets) ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((predictions - targets) / (targets + 1e-8))) * 100
        
        results = {
            'MAE': float(mae),
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAPE': float(mape),
            'predictions': predictions,
            'targets': targets
        }
        
        return results


def load_data():
    """加载预处理后的数据"""
    X_path = os.path.join(config.PROCESSED_DIR, 'X_train.npy')
    Y_path = os.path.join(config.PROCESSED_DIR, 'Y_train.npy')
    
    if not os.path.exists(X_path) or not os.path.exists(Y_path):
        print("预处理数据不存在，请先运行 data_preprocessing.py")
        return None, None, None
    
    X = np.load(X_path)
    Y = np.load(Y_path)
    
    print(f"加载数据: X.shape={X.shape}, Y.shape={Y.shape}")
    
    from data_preprocessing import split_data
    train_data, val_data, test_data = split_data(X, Y)
    
    return train_data, val_data, test_data


def create_dataloaders(train_data, val_data, test_data, batch_size=32):
    """创建数据加载器"""
    train_dataset = MetroDataset(train_data['X'], train_data['Y'])
    val_dataset = MetroDataset(val_data['X'], val_data['Y'])
    test_dataset = MetroDataset(test_data['X'], test_data['Y'])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader


def save_results(results, train_losses, val_losses, model_name='model'):
    """保存训练结果 - 按模型名称分目录存储"""
    # 创建模型专属结果目录
    model_results_dir = os.path.join(config.RESULTS_DIR, model_name)
    os.makedirs(model_results_dir, exist_ok=True)
    
    results_dict = {
        'MAE': results['MAE'],
        'MSE': results['MSE'],
        'RMSE': results['RMSE'],
        'MAPE': results['MAPE'],
        'train_losses': train_losses,
        'val_losses': val_losses
    }
    
    results_file = os.path.join(model_results_dir, f'{model_name}_results.json')
    with open(results_file, 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    np.save(os.path.join(model_results_dir, f'{model_name}_predictions.npy'), results['predictions'])
    np.save(os.path.join(model_results_dir, f'{model_name}_targets.npy'), results['targets'])
    
    print(f"\n结果已保存到 {model_results_dir}")


def train_model(model_name='stlstm', train_config=None):
    """
    训练指定模型的统一接口
    
    Args:
        model_name: 模型名称 ('lstm' 或 'stlstm')
        train_config: 训练配置，None则使用默认配置
    """
    print("="*70)
    print(f"地铁短时客流预测 - {model_name.upper()} 模型训练")
    print("="*70)
    
    train_data, val_data, test_data = load_data()
    if train_data is None:
        print("请先运行数据预处理!")
        return None
    
    device = config.DEVICE
    print(f"使用设备: {device}")
    
    if train_config is None:
        train_config = config.TRAIN_CONFIG
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data, val_data, test_data, 
        batch_size=train_config['batch_size']
    )
    
    # 根据模型名称创建对应模型
    if model_name.lower() == 'lstm':
        model = create_lstm_model('simple_lstm', config.LSTM_CONFIG)
    elif model_name.lower() == 'stlstm':
        # 加载邻接矩阵
        adj_path = os.path.join(config.PROCESSED_DIR, 'adj_matrix.npy')
        adj_matrix = None
        if os.path.exists(adj_path):
            adj_matrix = torch.FloatTensor(np.load(adj_path))
            print(f"已加载邻接矩阵: {adj_matrix.shape}")
        model = create_stlstm_model(config.STLSTM_CONFIG, adj_matrix)
    elif model_name.lower() == 'transformer':
        adj_path = os.path.join(config.PROCESSED_DIR, 'adj_matrix.npy')
        adj_matrix = None
        if os.path.exists(adj_path):
            adj_matrix = torch.FloatTensor(np.load(adj_path))
            print(f"已加载邻接矩阵: {adj_matrix.shape}")
        model = create_transformer_model(config.TRANSFORMER_CONFIG, adj_matrix)
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    
    print(f"\n模型结构: {model_name.upper()}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
    
    # 创建模型专属目录
    model_dir = os.path.join(config.MODELS_DIR, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    trainer = Trainer(model, train_loader, val_loader, train_config, device, model_name)
    train_losses, val_losses = trainer.train()
    
    model_path = os.path.join(model_dir, f'{model_name}_best_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"\n最佳模型已保存: {model_path}")
    
    print("\n" + "="*70)
    print("开始测试...")
    print("="*70)
    tester = Tester(model, test_loader, device)
    results = tester.test()
    
    print(f"\n测试结果:")
    print(f"  MAE:  {results['MAE']:.4f}")
    print(f"  MSE:  {results['MSE']:.4f}")
    print(f"  RMSE: {results['RMSE']:.4f}")
    print(f"  MAPE: {results['MAPE']:.2f}%")
    
    save_results(results, train_losses, val_losses, model_name)
    
    return results, train_losses, val_losses


def compare_models():
    """对比所有模型的结果"""
    print("\n" + "="*70)
    print("模型对比")
    print("="*70)
    
    models = ['lstm', 'stlstm', 'transformer']
    comparison = []
    
    for model_name in models:
        results_file = os.path.join(config.RESULTS_DIR, model_name, f'{model_name}_results.json')
        if os.path.exists(results_file):
            with open(results_file, 'r') as f:
                results = json.load(f)
            comparison.append({
                'Model': model_name.upper(),
                'MAE': f"{results['MAE']:.4f}",
                'MSE': f"{results['MSE']:.4f}",
                'RMSE': f"{results['RMSE']:.4f}",
                'MAPE': f"{results['MAPE']:.2f}%"
            })
    
    if comparison:
        import pandas as pd
        df = pd.DataFrame(comparison)
        print("\n" + df.to_string(index=False))
        
        comparison_file = os.path.join(config.RESULTS_DIR, 'model_comparison.csv')
        df.to_csv(comparison_file, index=False)
        print(f"\n对比结果已保存: {comparison_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='地铁短时客流预测')
    parser.add_argument('--model', type=str, default='stlstm', 
                        choices=['lstm', 'stlstm', 'transformer', 'all'],
                        help='选择模型: lstm, stlstm, transformer, 或 all')
    parser.add_argument('--compare', action='store_true',
                        help='对比所有模型结果')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_models()
        return
    
    if args.model == 'all':
        for model_name in ['lstm', 'stlstm', 'transformer']:
            print(f"\n{'='*70}")
            print(f"训练模型: {model_name.upper()}")
            print(f"{'='*70}")
            train_model(model_name)
        compare_models()
    else:
        train_model(args.model)


if __name__ == '__main__':
    main()
