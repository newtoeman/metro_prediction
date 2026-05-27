"""
地铁短时客流预测 - 可视化模块
用于绘制训练过程损失曲线和测试结果对比图
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import json
import config


def plot_training_loss(train_losses, val_losses, model_name='lstm', save_path=None):
    """
    绘制训练过程的损失曲线
    
    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        model_name: 模型名称
        save_path: 保存路径
    """
    plt.figure(figsize=(12, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss', marker='o', markersize=4)
    plt.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss', marker='s', markersize=4)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title(f'{model_name.upper()} Model - Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    min_val_loss = min(val_losses)
    min_val_epoch = val_losses.index(min_val_loss) + 1
    plt.axvline(x=min_val_epoch, color='g', linestyle='--', alpha=0.5, label=f'Best Val Loss (Epoch {min_val_epoch})')
    
    plt.annotate(f'Best Val Loss: {min_val_loss:.6f}',
                xy=(min_val_epoch, min_val_loss),
                xytext=(min_val_epoch + len(epochs)*0.1, min_val_loss + (max(val_losses)-min_val_loss)*0.1),
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                fontsize=10, color='green', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.FIGURES_DIR, f'{model_name}_training_loss.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练损失图已保存: {save_path}")
    plt.close()


def plot_metrics_bar(mae, mse, rmse, mape, model_name='lstm', save_path=None):
    """
    绘制测试指标柱状图
    
    Args:
        mae: 平均绝对误差
        mse: 均方误差
        rmse: 均方根误差
        mape: 平均绝对百分比误差
        model_name: 模型名称
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    metrics = ['MAE', 'MSE', 'RMSE']
    values = [mae, mse, rmse]
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    ax1 = axes[0]
    bars = ax1.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)
    ax1.set_ylabel('Value', fontsize=12)
    ax1.set_title(f'{model_name.upper()} Model - Error Metrics', fontsize=14, fontweight='bold')
    ax1.grid(True, axis='y', alpha=0.3)
    
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax2 = axes[1]
    bar = ax2.bar(['MAPE (%)'], [mape], color=['#9b59b6'], edgecolor='black', linewidth=1.5, alpha=0.8)
    ax2.set_ylabel('Percentage (%)', fontsize=12)
    ax2.set_title(f'{model_name.upper()} Model - MAPE', fontsize=14, fontweight='bold')
    ax2.grid(True, axis='y', alpha=0.3)
    
    for b, value in zip(bar, [mape]):
        height = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2., height,
                f'{value:.2f}%',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.FIGURES_DIR, f'{model_name}_metrics.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"评估指标图已保存: {save_path}")
    plt.close()


def plot_prediction_comparison(predictions, targets, num_samples=100, model_name='lstm', save_path=None):
    """
    绘制预测值与真实值的对比图
    
    Args:
        predictions: 预测值数组 (num_samples, pred_len, num_stations, 2)
        targets: 真实值数组 (num_samples, pred_len, num_stations, 2)
        num_samples: 要显示的样本数量
        model_name: 模型名称
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    sample_indices = np.random.choice(len(predictions), min(num_samples, len(predictions)), replace=False)
    sample_indices = np.sort(sample_indices)
    
    pred_sample = predictions[sample_indices]
    target_sample = targets[sample_indices]
    
    # 计算所有站点和第一个预测时间步的平均值
    in_flow_pred = pred_sample[:, 0, :, 0].mean(axis=1)
    in_flow_target = target_sample[:, 0, :, 0].mean(axis=1)
    
    out_flow_pred = pred_sample[:, 0, :, 1].mean(axis=1)
    out_flow_target = target_sample[:, 0, :, 1].mean(axis=1)
    
    ax1 = axes[0]
    ax1.plot(in_flow_target, 'b-', linewidth=2, label='Actual In-Flow', alpha=0.8)
    ax1.plot(in_flow_pred, 'r--', linewidth=2, label='Predicted In-Flow', alpha=0.8)
    ax1.fill_between(range(len(in_flow_target)), in_flow_target, alpha=0.2, color='blue')
    ax1.fill_between(range(len(in_flow_pred)), in_flow_pred, alpha=0.2, color='red')
    ax1.set_xlabel('Sample Index', fontsize=11)
    ax1.set_ylabel('Average In-Flow', fontsize=11)
    ax1.set_title(f'{model_name.upper()} Model - In-Flow Prediction Comparison', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(out_flow_target, 'g-', linewidth=2, label='Actual Out-Flow', alpha=0.8)
    ax2.plot(out_flow_pred, 'orange', linestyle='--', linewidth=2, label='Predicted Out-Flow', alpha=0.8)
    ax2.fill_between(range(len(out_flow_target)), out_flow_target, alpha=0.2, color='green')
    ax2.fill_between(range(len(out_flow_pred)), out_flow_pred, alpha=0.2, color='orange')
    ax2.set_xlabel('Sample Index', fontsize=11)
    ax2.set_ylabel('Average Out-Flow', fontsize=11)
    ax2.set_title(f'{model_name.upper()} Model - Out-Flow Prediction Comparison', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.FIGURES_DIR, f'{model_name}_prediction_comparison.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"预测对比图已保存: {save_path}")
    plt.close()


def plot_scatter(predictions, targets, model_name='lstm', save_path=None):
    """
    绘制预测值与真实值的散点图
    
    Args:
        predictions: 预测值数组 (num_samples, pred_len, num_stations, 2)
        targets: 真实值数组 (num_samples, pred_len, num_stations, 2)
        model_name: 模型名称
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 提取进站和出站数据
    in_pred = predictions[:, :, :, 0].flatten()
    in_target = targets[:, :, :, 0].flatten()
    
    out_pred = predictions[:, :, :, 1].flatten()
    out_target = targets[:, :, :, 1].flatten()
    
    sample_size = min(5000, len(in_pred))
    indices = np.random.choice(len(in_pred), sample_size, replace=False)
    in_pred_sample = in_pred[indices]
    in_target_sample = in_target[indices]
    
    ax1 = axes[0]
    ax1.scatter(in_target_sample, in_pred_sample, alpha=0.5, s=20, c='blue', edgecolors='none')
    max_val = max(in_target_sample.max(), in_pred_sample.max())
    ax1.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax1.set_xlabel('Actual In-Flow', fontsize=12)
    ax1.set_ylabel('Predicted In-Flow', fontsize=12)
    ax1.set_title(f'{model_name.upper()} - In-Flow Scatter Plot', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    indices = np.random.choice(len(out_pred), sample_size, replace=False)
    out_pred_sample = out_pred[indices]
    out_target_sample = out_target[indices]
    
    ax2 = axes[1]
    ax2.scatter(out_target_sample, out_pred_sample, alpha=0.5, s=20, c='green', edgecolors='none')
    max_val = max(out_target_sample.max(), out_pred_sample.max())
    ax2.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax2.set_xlabel('Actual Out-Flow', fontsize=12)
    ax2.set_ylabel('Predicted Out-Flow', fontsize=12)
    ax2.set_title(f'{model_name.upper()} - Out-Flow Scatter Plot', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.FIGURES_DIR, f'{model_name}_scatter.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"散点图已保存: {save_path}")
    plt.close()


def visualize_all(model_name='lstm'):
    """
    生成所有可视化图表
    
    Args:
        model_name: 模型名称
    """
    print("="*60)
    print(f"生成 {model_name.upper()} 模型的可视化图表...")
    print("="*60)
    
    results_file = os.path.join(config.RESULTS_DIR, f'{model_name}_results.json')
    if not os.path.exists(results_file):
        print(f"结果文件不存在: {results_file}")
        return
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    train_losses = results.get('train_losses', [])
    val_losses = results.get('val_losses', [])
    
    if train_losses and val_losses:
        plot_training_loss(train_losses, val_losses, model_name)
    
    mae = results.get('MAE', 0)
    mse = results.get('MSE', 0)
    rmse = results.get('RMSE', 0)
    mape = results.get('MAPE', 0)
    
    plot_metrics_bar(mae, mse, rmse, mape, model_name)
    
    predictions_file = os.path.join(config.RESULTS_DIR, f'{model_name}_predictions.npy')
    targets_file = os.path.join(config.RESULTS_DIR, f'{model_name}_targets.npy')
    
    if os.path.exists(predictions_file) and os.path.exists(targets_file):
        predictions = np.load(predictions_file)
        targets = np.load(targets_file)
        
        plot_prediction_comparison(predictions, targets, num_samples=100, model_name=model_name)
        plot_scatter(predictions, targets, model_name=model_name)
    
    print(f"\n所有图表已保存到 {config.FIGURES_DIR}")


if __name__ == '__main__':
    visualize_all('lstm')
