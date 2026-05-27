"""
ST-LSTM 模型可视化模块
用于生成 ST-LSTM 模型的训练过程和测试结果图表
支持与基准 LSTM 模型的对比
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import json
import config


def plot_training_loss(train_losses, val_losses, model_name='stlstm', save_path=None):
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
    plt.axvline(x=min_val_epoch, color='g', linestyle='--', alpha=0.5)
    
    plt.annotate(f'Best Val Loss: {min_val_loss:.2f}',
                xy=(min_val_epoch, min_val_loss),
                xytext=(min_val_epoch + len(epochs)*0.1, min_val_loss + (max(val_losses)-min_val_loss)*0.1),
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                fontsize=10, color='green', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path is None:
        model_dir = os.path.join(config.FIGURES_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, f'{model_name}_training_loss.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练损失图已保存: {save_path}")
    plt.close()


def plot_metrics_bar(mae, mse, rmse, mape, model_name='stlstm', save_path=None):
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
        model_dir = os.path.join(config.FIGURES_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, f'{model_name}_metrics.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"评估指标图已保存: {save_path}")
    plt.close()


def plot_prediction_comparison(predictions, targets, num_samples=100, model_name='stlstm', save_path=None):
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()
    
    sample_size = min(num_samples, len(pred_flat))
    indices = np.random.choice(len(pred_flat), sample_size, replace=False)
    pred_sample = pred_flat[indices]
    target_sample = target_flat[indices]
    
    plt.figure(figsize=(14, 6))
    
    x = np.arange(len(pred_sample))
    width = 0.35
    
    plt.bar(x - width/2, target_sample, width, label='Actual', color='#3498db', alpha=0.8)
    plt.bar(x + width/2, pred_sample, width, label='Predicted', color='#e74c3c', alpha=0.8)
    
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Passenger Flow', fontsize=12)
    plt.title(f'{model_name.upper()} Model - Prediction vs Actual (Random {sample_size} Samples)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        model_dir = os.path.join(config.FIGURES_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, f'{model_name}_prediction_comparison.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"预测对比图已保存: {save_path}")
    plt.close()


def plot_scatter(predictions, targets, model_name='stlstm', save_path=None):
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()
    
    sample_size = min(5000, len(pred_flat))
    indices = np.random.choice(len(pred_flat), sample_size, replace=False)
    pred_sample = pred_flat[indices]
    target_sample = target_flat[indices]
    
    plt.figure(figsize=(10, 10))
    
    plt.scatter(target_sample, pred_sample, alpha=0.5, s=20, c='#3498db', edgecolors='none')
    
    max_val = max(target_sample.max(), pred_sample.max())
    plt.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Value', fontsize=12)
    plt.ylabel('Predicted Value', fontsize=12)
    plt.title(f'{model_name.upper()} Model - Scatter Plot', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        model_dir = os.path.join(config.FIGURES_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, f'{model_name}_scatter.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"散点图已保存: {save_path}")
    plt.close()


def plot_model_comparison(lstm_results, stlstm_results, save_path=None):
    """
    绘制 LSTM 和 ST-LSTM 模型对比图
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    ax1 = axes[0, 0]
    metrics = ['MAE', 'MSE', 'RMSE']
    lstm_values = [lstm_results['MAE'], lstm_results['MSE'], lstm_results['RMSE']]
    stlstm_values = [stlstm_results['MAE'], stlstm_results['MSE'], stlstm_results['RMSE']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, lstm_values, width, label='LSTM', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, stlstm_values, width, label='ST-LSTM', color='#e74c3c', alpha=0.8)
    
    ax1.set_ylabel('Value', fontsize=12)
    ax1.set_title('Error Metrics Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.legend(fontsize=11)
    ax1.grid(True, axis='y', alpha=0.3)
    
    for bar, value in zip(bars1, lstm_values):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{value:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar, value in zip(bars2, stlstm_values):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{value:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax2 = axes[0, 1]
    improvement_mae = (lstm_results['MAE'] - stlstm_results['MAE']) / lstm_results['MAE'] * 100
    improvement_mse = (lstm_results['MSE'] - stlstm_results['MSE']) / lstm_results['MSE'] * 100
    improvement_rmse = (lstm_results['RMSE'] - stlstm_results['RMSE']) / lstm_results['RMSE'] * 100
    
    improvements = [improvement_mae, improvement_mse, improvement_rmse]
    colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]
    
    bars = ax2.bar(metrics, improvements, color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)
    ax2.set_ylabel('Improvement (%)', fontsize=12)
    ax2.set_title('ST-LSTM Improvement over LSTM', fontsize=14, fontweight='bold')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.grid(True, axis='y', alpha=0.3)
    
    for bar, value in zip(bars, improvements):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.1f}%', ha='center', va='bottom' if value > 0 else 'top', fontsize=11, fontweight='bold')
    
    ax3 = axes[1, 0]
    if 'train_losses' in lstm_results and 'train_losses' in stlstm_results:
        lstm_train = lstm_results['train_losses']
        stlstm_train = stlstm_results['train_losses']
        
        ax3.plot(range(1, len(lstm_train)+1), lstm_train, 'b-', linewidth=2, label='LSTM Train', alpha=0.7)
        ax3.plot(range(1, len(stlstm_train)+1), stlstm_train, 'r-', linewidth=2, label='ST-LSTM Train', alpha=0.7)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Training Loss', fontsize=12)
        ax3.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    if 'val_losses' in lstm_results and 'val_losses' in stlstm_results:
        lstm_val = lstm_results['val_losses']
        stlstm_val = stlstm_results['val_losses']
        
        ax4.plot(range(1, len(lstm_val)+1), lstm_val, 'b-', linewidth=2, label='LSTM Val', alpha=0.7)
        ax4.plot(range(1, len(stlstm_val)+1), stlstm_val, 'r-', linewidth=2, label='ST-LSTM Val', alpha=0.7)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Validation Loss', fontsize=12)
        ax4.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=11)
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.FIGURES_DIR, 'model_comparison.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"模型对比图已保存: {save_path}")
    plt.close()


def visualize_stlstm():
    """
    生成 ST-LSTM 模型的所有可视化图表
    """
    print("="*60)
    print("生成 ST-LSTM 模型的可视化图表...")
    print("="*60)
    
    results_file = os.path.join(config.RESULTS_DIR, 'stlstm', 'stlstm_results.json')
    if not os.path.exists(results_file):
        print(f"结果文件不存在: {results_file}")
        return None
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    train_losses = results.get('train_losses', [])
    val_losses = results.get('val_losses', [])
    
    if train_losses and val_losses:
        plot_training_loss(train_losses, val_losses, 'stlstm')
    
    mae = results.get('MAE', 0)
    mse = results.get('MSE', 0)
    rmse = results.get('RMSE', 0)
    mape = results.get('MAPE', 0)
    
    plot_metrics_bar(mae, mse, rmse, mape, 'stlstm')
    
    predictions_file = os.path.join(config.RESULTS_DIR, 'stlstm', 'stlstm_predictions.npy')
    targets_file = os.path.join(config.RESULTS_DIR, 'stlstm', 'stlstm_targets.npy')
    
    if os.path.exists(predictions_file) and os.path.exists(targets_file):
        predictions = np.load(predictions_file)
        targets = np.load(targets_file)
        
        plot_prediction_comparison(predictions, targets, num_samples=100, model_name='stlstm')
        plot_scatter(predictions, targets, model_name='stlstm')
    
    print(f"\nST-LSTM 图表已保存到 {config.FIGURES_DIR}/stlstm/")
    
    return results


def visualize_comparison():
    """
    生成 LSTM 和 ST-LSTM 模型对比图
    """
    print("="*60)
    print("生成模型对比图表...")
    print("="*60)
    
    lstm_results_file = os.path.join(config.RESULTS_DIR, 'lstm_results.json')
    stlstm_results_file = os.path.join(config.RESULTS_DIR, 'stlstm', 'stlstm_results.json')
    
    if not os.path.exists(lstm_results_file):
        print(f"LSTM 结果文件不存在: {lstm_results_file}")
        return
    
    if not os.path.exists(stlstm_results_file):
        print(f"ST-LSTM 结果文件不存在: {stlstm_results_file}")
        return
    
    with open(lstm_results_file, 'r') as f:
        lstm_results = json.load(f)
    
    with open(stlstm_results_file, 'r') as f:
        stlstm_results = json.load(f)
    
    plot_model_comparison(lstm_results, stlstm_results)
    
    print("\n" + "="*60)
    print("模型性能对比总结")
    print("="*60)
    print(f"{'指标':<10} {'LSTM':>15} {'ST-LSTM':>15} {'提升':>15}")
    print("-"*60)
    
    mae_imp = (lstm_results['MAE'] - stlstm_results['MAE']) / lstm_results['MAE'] * 100
    mse_imp = (lstm_results['MSE'] - stlstm_results['MSE']) / lstm_results['MSE'] * 100
    rmse_imp = (lstm_results['RMSE'] - stlstm_results['RMSE']) / lstm_results['RMSE'] * 100
    
    print(f"{'MAE':<10} {lstm_results['MAE']:>15.4f} {stlstm_results['MAE']:>15.4f} {mae_imp:>14.2f}%")
    print(f"{'MSE':<10} {lstm_results['MSE']:>15.4f} {stlstm_results['MSE']:>15.4f} {mse_imp:>14.2f}%")
    print(f"{'RMSE':<10} {lstm_results['RMSE']:>15.4f} {stlstm_results['RMSE']:>15.4f} {rmse_imp:>14.2f}%")
    print("-"*60)
    
    print(f"\n对比图已保存到 {config.FIGURES_DIR}/model_comparison.png")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='ST-LSTM 模型可视化')
    parser.add_argument('--mode', type=str, default='all', 
                        choices=['stlstm', 'comparison', 'all'],
                        help='可视化模式: stlstm, comparison, all')
    
    args = parser.parse_args()
    
    if args.mode in ['stlstm', 'all']:
        visualize_stlstm()
    
    if args.mode in ['comparison', 'all']:
        visualize_comparison()
