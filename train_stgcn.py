"""
ST-GCN 模型训练脚本
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import json

import config
from models.stgcn_model import create_stgcn_model, normalize_adjacency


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


class STGCNTrainer:
    """ST-GCN 训练器"""
    
    def __init__(self, model, train_loader, val_loader, adj, config_dict, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.adj = adj.to(device)
        self.device = device
        
        self.epochs = config_dict['epochs']
        self.learning_rate = config_dict['learning_rate']
        self.weight_decay = config_dict['weight_decay']
        self.teacher_forcing_ratio = config_dict.get('teacher_forcing_ratio', 0.5)
        self.teacher_forcing_decay = config_dict.get('teacher_forcing_decay', 0.95)
        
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
            patience=config_dict.get('scheduler_patience', 8)
        )
        
        self.early_stopping = EarlyStopping(
            patience=config_dict.get('early_stopping_patience', 20),
            mode='min'
        )
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
    
    def train_epoch(self, current_tf_ratio):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_X, batch_Y in tqdm(self.train_loader, desc="Training", leave=False):
            batch_X = batch_X.to(self.device)
            batch_Y = batch_Y.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(
                batch_X, 
                self.adj, 
                teacher_forcing_ratio=current_tf_ratio,
                targets=batch_Y
            )
            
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
                
                outputs = self.model(batch_X, self.adj, teacher_forcing_ratio=0.0)
                
                loss = self.criterion(outputs, batch_Y)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self):
        """完整训练流程"""
        print(f"\n开始训练 ST-GCN... 设备: {self.device}")
        print(f"总epoch数: {self.epochs}")
        
        current_tf_ratio = self.teacher_forcing_ratio
        
        for epoch in range(self.epochs):
            train_loss = self.train_epoch(current_tf_ratio)
            val_loss = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            current_tf_ratio = max(0.0, current_tf_ratio * self.teacher_forcing_decay)
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                print(f"Epoch {epoch+1}/{self.epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}, TF: {current_tf_ratio:.3f} [BEST]")
            else:
                print(f"Epoch {epoch+1}/{self.epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}, TF: {current_tf_ratio:.3f}")
            
            if self.early_stopping(val_loss):
                print(f"早停触发，在 epoch {epoch+1}")
                break
        
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return self.train_losses, self.val_losses


def evaluate_model(model, test_loader, adj, device):
    """评估模型"""
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_Y in test_loader:
            batch_X = batch_X.to(device)
            
            predictions = model(batch_X, adj, teacher_forcing_ratio=0.0)
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(batch_Y.numpy())
    
    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    mae = np.mean(np.abs(predictions - targets))
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    
    mask = targets != 0
    mape = np.mean(np.abs((targets[mask] - predictions[mask]) / targets[mask])) * 100
    
    metrics = {
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse),
        'MAPE': float(mape)
    }
    
    return metrics, predictions, targets


def load_data():
    """加载预处理数据"""
    processed_dir = config.PROCESSED_DIR
    
    X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
    Y_train = np.load(os.path.join(processed_dir, 'Y_train.npy'))
    adj_matrix = np.load(os.path.join(processed_dir, 'adj_matrix.npy'))
    
    total_samples = len(X_train)
    train_size = int(total_samples * 0.8)
    
    X_val = X_train[train_size:]
    Y_val = Y_train[train_size:]
    X_train = X_train[:train_size]
    Y_train = Y_train[:train_size]
    
    X_test = X_val[:len(X_val)//2]
    Y_test = Y_val[:len(Y_val)//2]
    X_val = X_val[len(X_val)//2:]
    Y_val = Y_val[len(Y_val)//2:]
    
    print(f"训练集: {X_train.shape}")
    print(f"验证集: {X_val.shape}")
    print(f"测试集: {X_test.shape}")
    print(f"邻接矩阵: {adj_matrix.shape}")
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test, adj_matrix


def main():
    """主函数"""
    device = config.DEVICE
    print(f"使用设备: {device}")
    
    X_train, Y_train, X_val, Y_val, X_test, Y_test, adj_matrix = load_data()
    
    adj_tensor = torch.FloatTensor(adj_matrix)
    adj_normalized = normalize_adjacency(adj_tensor)
    
    train_dataset = MetroDataset(X_train, Y_train)
    val_dataset = MetroDataset(X_val, Y_val)
    test_dataset = MetroDataset(X_test, Y_test)
    
    train_config = config.STGCN_TRAIN_CONFIG
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=train_config['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    model = create_stgcn_model(config.STGCN_CONFIG)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")
    
    trainer = STGCNTrainer(
        model, train_loader, val_loader, adj_normalized, train_config, device
    )
    
    train_losses, val_losses = trainer.train()
    
    results_dir = os.path.join(config.RESULTS_DIR, 'stgcn')
    os.makedirs(results_dir, exist_ok=True)
    
    model_dir = os.path.join(config.MODELS_DIR, 'stgcn')
    os.makedirs(model_dir, exist_ok=True)
    
    torch.save(model.state_dict(), os.path.join(model_dir, 'stgcn_best_model.pth'))
    
    metrics, predictions, targets = evaluate_model(model, test_loader, adj_normalized.to(device), device)
    
    print("\n" + "="*50)
    print("测试结果:")
    print("="*50)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    results = {
        'model': 'ST-GCN',
        'metrics': metrics,
        'train_config': train_config,
        'model_config': config.STGCN_CONFIG,
        'train_losses': train_losses,
        'val_losses': val_losses
    }
    
    with open(os.path.join(results_dir, 'stgcn_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    np.save(os.path.join(results_dir, 'stgcn_predictions.npy'), predictions)
    np.save(os.path.join(results_dir, 'stgcn_targets.npy'), targets)
    
    print(f"\n结果已保存到: {results_dir}")
    print(f"模型已保存到: {model_dir}")
    
    return metrics


if __name__ == '__main__':
    main()
