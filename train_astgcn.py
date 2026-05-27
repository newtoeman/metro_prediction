"""
AST-GCN 模型训练脚本
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import config
from models.astgcn_model import ASTGCN, normalize_adjacency, create_astgcn_model


class MetroDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class ASTGCNTrainer:
    def __init__(self, model, train_loader, val_loader, adj, config_dict, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.adj = adj.to(device)
        self.config = config_dict
        self.device = device
        
        self.criterion = nn.L1Loss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config_dict['learning_rate'],
            weight_decay=config_dict['weight_decay']
        )
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=config_dict['scheduler_factor'],
            patience=config_dict['scheduler_patience']
        )
        
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
        
        self.teacher_forcing_ratio = config_dict['teacher_forcing_ratio']
        self.teacher_forcing_decay = config_dict['teacher_forcing_decay']
    
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        
        teacher_forcing = self.teacher_forcing_ratio * (self.teacher_forcing_decay ** epoch)
        
        pbar = tqdm(self.train_loader, desc=f"Training")
        for batch_X, batch_Y in pbar:
            batch_X = batch_X.to(self.device)
            batch_Y = batch_Y.to(self.device)
            
            self.optimizer.zero_grad()
            
            predictions = self.model(
                batch_X, self.adj,
                teacher_forcing_ratio=teacher_forcing,
                targets=batch_Y
            )
            
            loss = self.criterion(predictions, batch_Y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / len(self.train_loader)
    
    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_Y in self.val_loader:
                batch_X = batch_X.to(self.device)
                batch_Y = batch_Y.to(self.device)
                
                predictions = self.model(batch_X, self.adj, teacher_forcing_ratio=0.0)
                
                loss = self.criterion(predictions, batch_Y)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self):
        print(f"\n开始训练 AST-GCN... 设备: {self.device}")
        print(f"总epoch数: {self.config['epochs']}")
        
        for epoch in range(1, self.config['epochs'] + 1):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate(epoch)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            best_marker = " [BEST]" if val_loss < self.best_val_loss else ""
            print(f"Epoch {epoch}/{self.config['epochs']} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}{best_marker}")
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if self.patience_counter >= self.config['early_stopping_patience']:
                print(f"早停: 验证损失在 {self.config['early_stopping_patience']} 个epoch内未改善")
                break
        
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return self.train_losses, self.val_losses


def evaluate_model(model, test_loader, adj, device, y_mean, y_std):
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
    
    predictions = predictions * y_std + y_mean
    targets = targets * y_std + y_mean
    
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
    processed_dir = config.PROCESSED_DIR
    
    X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
    Y_train = np.load(os.path.join(processed_dir, 'Y_train.npy'))
    adj_matrix = np.load(os.path.join(processed_dir, 'adj_matrix.npy'))
    
    y_mean = Y_train.mean()
    y_std = Y_train.std() + 1e-8
    
    Y_train_norm = (Y_train - y_mean) / y_std
    
    x_flow = X_train[:, :, :, :2]
    x_ext = X_train[:, :, :, 2:]
    x_flow_mean = x_flow.mean()
    x_flow_std = x_flow.std() + 1e-8
    x_flow_norm = (x_flow - x_flow_mean) / x_flow_std
    X_train_norm = np.concatenate([x_flow_norm, x_ext], axis=-1)
    
    total_samples = len(X_train_norm)
    train_size = int(total_samples * 0.8)
    
    X_val = X_train_norm[train_size:]
    Y_val = Y_train_norm[train_size:]
    X_train_norm = X_train_norm[:train_size]
    Y_train_norm = Y_train_norm[:train_size]
    
    X_test = X_val[:len(X_val)//2]
    Y_test = Y_val[:len(Y_val)//2]
    X_val = X_val[len(X_val)//2:]
    Y_val = Y_val[len(Y_val)//2:]
    
    print(f"训练集: {X_train_norm.shape}")
    print(f"验证集: {X_val.shape}")
    print(f"测试集: {X_test.shape}")
    print(f"邻接矩阵: {adj_matrix.shape}")
    print(f"归一化参数: Y_mean={y_mean:.2f}, Y_std={y_std:.2f}")
    
    return X_train_norm, Y_train_norm, X_val, Y_val, X_test, Y_test, adj_matrix, y_mean, y_std


def main():
    device = config.DEVICE
    print(f"使用设备: {device}")
    
    X_train, Y_train, X_val, Y_val, X_test, Y_test, adj_matrix, y_mean, y_std = load_data()
    
    adj_tensor = torch.FloatTensor(adj_matrix)
    adj_normalized = normalize_adjacency(adj_tensor)
    
    train_dataset = MetroDataset(X_train, Y_train)
    val_dataset = MetroDataset(X_val, Y_val)
    test_dataset = MetroDataset(X_test, Y_test)
    
    train_config = {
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
    
    model_config = {
        'num_nodes': config.NUM_STATIONS,
        'in_channels': config.NUM_FEATURES,
        'out_channels': 2,
        'hidden_channels': [128, 128, 256, 256],
        'kernel_size': 3,
        'dropout': 0.2,
    }
    
    model = create_astgcn_model(model_config)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")
    
    trainer = ASTGCNTrainer(
        model, train_loader, val_loader, adj_normalized, train_config, device
    )
    
    train_losses, val_losses = trainer.train()
    
    results_dir = os.path.join(config.RESULTS_DIR, 'astgcn')
    os.makedirs(results_dir, exist_ok=True)
    
    model_dir = os.path.join(config.MODELS_DIR, 'astgcn')
    os.makedirs(model_dir, exist_ok=True)
    
    torch.save(model.state_dict(), os.path.join(model_dir, 'astgcn_best_model.pth'))
    
    metrics, predictions, targets = evaluate_model(model, test_loader, adj_normalized.to(device), device, y_mean, y_std)
    
    print("\n" + "="*50)
    print("测试结果:")
    print("="*50)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    results = {
        'model': 'AST-GCN',
        'metrics': metrics,
        'train_config': train_config,
        'model_config': model_config,
        'train_losses': train_losses,
        'val_losses': val_losses
    }
    
    with open(os.path.join(results_dir, 'astgcn_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    np.save(os.path.join(results_dir, 'astgcn_predictions.npy'), predictions)
    np.save(os.path.join(results_dir, 'astgcn_targets.npy'), targets)
    
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('AST-GCN Training Loss')
    plt.legend()
    plt.savefig(os.path.join(results_dir, 'astgcn_loss.png'))
    plt.close()
    
    print(f"\n结果已保存到: {results_dir}")
    print(f"模型已保存到: {model_dir}")


if __name__ == '__main__':
    main()
