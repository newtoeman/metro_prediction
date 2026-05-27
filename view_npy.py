import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_npy_file(file_path):
    data = np.load(file_path)
    return data


def print_array_info(file_path, array):
    print(f"\n{'='*60}")
    print(f"文件: {file_path}")
    print(f"{'='*60}")
    print(f"形状: {array.shape}")
    print(f"数据类型: {array.dtype}")
    print(f"最小值: {array.min():.4f}")
    print(f"最大值: {array.max():.4f}")
    print(f"均值: {array.mean():.4f}")
    print(f"标准差: {array.std():.4f}")
    print(f"前10个值: {array.flatten()[:10]}")
    
    if len(array.shape) == 4:
        print(f"\n维度含义:")
        print(f"  - 样本数: {array.shape[0]}")
        print(f"  - 时间步: {array.shape[1]}")
        print(f"  - 站点数: {array.shape[2]}")
        print(f"  - 流入/流出: {array.shape[3]}")


def calculate_metrics(predictions, targets):
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions - targets))
    mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
    
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2
    }


def plot_predictions(predictions, targets, model_name, save_path=None):
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'{model_name} 模型预测结果分析', fontsize=14, fontweight='bold')
    
    ax1 = axes[0, 0]
    ax1.plot(target_flat[:200], label='真实值', alpha=0.7)
    ax1.plot(pred_flat[:200], label='预测值', alpha=0.7)
    ax1.set_xlabel('样本索引')
    ax1.set_ylabel('客流值')
    ax1.set_title('预测值 vs 真实值 (前200个样本)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    ax2.scatter(target_flat, pred_flat, alpha=0.3, s=5)
    min_val = min(target_flat.min(), pred_flat.min())
    max_val = max(target_flat.max(), pred_flat.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', label='理想预测线')
    ax2.set_xlabel('真实值')
    ax2.set_ylabel('预测值')
    ax2.set_title('散点图: 预测值 vs 真实值')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    errors = pred_flat - target_flat
    ax3.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='r', linestyle='--', label='零误差线')
    ax3.set_xlabel('预测误差')
    ax3.set_ylabel('频数')
    ax3.set_title('预测误差分布')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    metrics = calculate_metrics(predictions, targets)
    metrics_text = '\n'.join([f'{k}: {v:.4f}' for k, v in metrics.items()])
    ax4.text(0.5, 0.5, metrics_text, transform=ax4.transAxes, 
             fontsize=14, verticalalignment='center', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             family='monospace')
    ax4.set_title('评估指标')
    ax4.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")
    
    plt.show()
    return metrics


def explore_results_dir(results_dir='results'):
    results_path = Path(results_dir)
    
    npy_files = list(results_path.rglob('*.npy'))
    
    print(f"\n在 {results_dir} 目录下找到 {len(npy_files)} 个 .npy 文件:")
    for f in npy_files:
        print(f"  - {f.relative_to(results_path)}")
    
    return npy_files


def view_all_models(results_dir='results'):
    results_path = Path(results_dir)
    
    model_dirs = [d for d in results_path.iterdir() if d.is_dir()]
    
    all_metrics = {}
    
    for model_dir in model_dirs:
        model_name = model_dir.name
        pred_file = model_dir / f"{model_name}_predictions.npy"
        target_file = model_dir / f"{model_name}_targets.npy"
        
        if pred_file.exists() and target_file.exists():
            print(f"\n{'#'*60}")
            print(f"模型: {model_name.upper()}")
            print(f"{'#'*60}")
            
            predictions = load_npy_file(pred_file)
            targets = load_npy_file(target_file)
            
            print_array_info(pred_file, predictions)
            print_array_info(target_file, targets)
            
            metrics = plot_predictions(predictions, targets, model_name.upper())
            all_metrics[model_name] = metrics
    
    root_pred = results_path / "lstm_predictions.npy"
    root_target = results_path / "lstm_targets.npy"
    
    if root_pred.exists() and root_target.exists():
        print(f"\n{'#'*60}")
        print(f"模型: LSTM (根目录)")
        print(f"{'#'*60}")
        
        predictions = load_npy_file(root_pred)
        targets = load_npy_file(root_target)
        
        print_array_info(root_pred, predictions)
        print_array_info(root_target, targets)
        
        metrics = plot_predictions(predictions, targets, "LSTM")
        all_metrics['lstm'] = metrics
    
    print(f"\n{'='*60}")
    print("所有模型评估指标汇总")
    print(f"{'='*60}")
    print(f"{'模型':<15} {'RMSE':<12} {'MAE':<12} {'MAPE(%)':<12} {'R2':<12}")
    print("-" * 60)
    for model_name, metrics in all_metrics.items():
        print(f"{model_name:<15} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} {metrics['MAPE']:<12.4f} {metrics['R2']:<12.4f}")
    
    return all_metrics


def view_single_npy(file_path):
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"错误: 文件 {file_path} 不存在!")
        return
    
    data = load_npy_file(file_path)
    print_array_info(file_path, data)
    
    if data.ndim <= 2:
        plt.figure(figsize=(12, 5))
        
        if data.ndim == 1:
            plt.plot(data)
            plt.xlabel('索引')
            plt.ylabel('值')
        else:
            plt.imshow(data, aspect='auto', cmap='viridis')
            plt.colorbar(label='值')
            plt.xlabel('列索引')
            plt.ylabel('行索引')
        
        plt.title(f'{file_path.name} 数据可视化')
        plt.tight_layout()
        plt.show()
    
    return data


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        view_single_npy(file_path)
    else:
        print("=" * 60)
        print("地铁客流预测结果查看工具")
        print("=" * 60)
        print("\n使用方式:")
        print("  1. 查看所有模型结果: python view_npy.py")
        print("  2. 查看单个npy文件: python view_npy.py <文件路径>")
        print("\n开始查看所有模型结果...\n")
        
        view_all_models('results')
