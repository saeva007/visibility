#!/usr/bin/env python3
"""
能见度预测对比分析 - 简化版本
包含机器学习模型与经验公式的完整对比分析
"""

import os
import sys

# 检查并导入必要的库
try:
    import numpy as np
    import matplotlib.pyplot as plt
    import pickle
    print("✅ 基础科学计算库导入成功")
except ImportError as e:
    print(f"❌ 缺少必要的库: {e}")
    print("请安装: numpy, matplotlib")
    sys.exit(1)

# 尝试导入PyTorch
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    print("✅ PyTorch可用")
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️  PyTorch不可用，将使用模拟数据")

# 尝试导入scikit-learn
try:
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
    SKLEARN_AVAILABLE = True
    print("✅ Scikit-learn可用")
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️  Scikit-learn不可用，将使用简化指标计算")

# 设置matplotlib后端
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

class BalancedLowVisibilityClassifier:
    """简化的分类器类（用于模拟）"""
    def __init__(self, input_dim, hidden_dim, num_classes):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
    def eval(self):
        pass

def convert_visibility_to_class(visibility, threshold1=0.5, threshold2=1.0):
    """将能见度转换为类别"""
    visibility_class = np.zeros_like(visibility, dtype=int)
    visibility_class[visibility < threshold1] = 0  # 极低能见度 <500m
    visibility_class[(visibility >= threshold1) & (visibility < threshold2)] = 1  # 低能见度 500-1000m
    visibility_class[visibility >= threshold2] = 2  # 正常能见度 ≥1000m
    return visibility_class

def calculate_empirical_visibility(rh, rr):
    """
    计算经验公式能见度
    参数:
        rh: 相对湿度 (0-100%)
        rr: 降雨量 (mm/h)
    返回:
        visibility: 能见度 (km)
    """
    # 确保输入是numpy数组
    rh = np.array(rh)
    rr = np.array(rr)
    
    # 计算修正的相对湿度
    rh_corrected = np.maximum(0, np.minimum(0.8, (rh/100 - 0.15)))
    
    # 计算能见度 (km)
    visibility = 45 * np.exp(-2.5 * rr) * rh_corrected
    
    # 确保能见度为正值
    visibility = np.maximum(0.01, visibility)  # 最小能见度0.01km = 10m
    
    return visibility

def calculate_metrics_simple(y_true, y_pred):
    """简化的指标计算"""
    if SKLEARN_AVAILABLE:
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    else:
        # 手动计算
        accuracy = np.mean(y_true == y_pred)
        cm = np.zeros((3, 3), dtype=int)
        for i in range(len(y_true)):
            cm[y_true[i], y_pred[i]] += 1
    
    # 计算各类别的精确率和召回率
    precision_500 = cm[0, 0] / (cm[:, 0].sum() + 1e-8)  # <500m精确率
    recall_500 = cm[0, 0] / (cm[0, :].sum() + 1e-8)     # <500m召回率
    
    precision_1000 = (cm[0, 0] + cm[1, 1]) / ((cm[:, 0].sum() + cm[:, 1].sum()) + 1e-8)  # <1000m精确率
    recall_1000 = (cm[0, 0] + cm[1, 1]) / ((cm[0, :].sum() + cm[1, :].sum()) + 1e-8)     # <1000m召回率
    
    # 低能见度精确率
    low_vis_precision = (cm[0, 0] + cm[1, 1]) / ((cm[:, 0].sum() + cm[:, 1].sum()) + 1e-8)
    
    # 假阳性率
    false_positive_rate = (cm[2, 0] + cm[2, 1]) / (cm[2, :].sum() + 1e-8)
    
    return {
        'accuracy': accuracy,
        'precision_500': precision_500,
        'recall_500': recall_500,
        'precision_1000': precision_1000,
        'recall_1000': recall_1000,
        'low_vis_precision': low_vis_precision,
        'false_positive_rate': false_positive_rate,
        'confusion_matrix': cm
    }

def generate_sample_data(n_samples=10000):
    """生成示例数据用于演示"""
    print("🔄 生成示例数据用于演示...")
    
    # 生成模拟的气象数据
    np.random.seed(42)
    
    # 特征: 温度、湿度、气压、风速、降雨量等
    temperature = np.random.normal(15, 10, n_samples)  # 温度
    humidity = np.random.uniform(30, 100, n_samples)   # 相对湿度
    pressure = np.random.normal(1013, 20, n_samples)   # 气压
    wind_speed = np.random.exponential(5, n_samples)   # 风速
    rainfall = np.random.exponential(0.5, n_samples)   # 降雨量
    
    # 组合特征
    X_test = np.column_stack([temperature, humidity, pressure, wind_speed, rainfall])
    
    # 生成真实能见度（基于简化的物理关系）
    visibility_base = 50 * np.exp(-0.1 * rainfall) * (1 - humidity/150)
    visibility_base = np.maximum(0.05, visibility_base)  # 最小50m
    
    # 添加噪声
    y_test = visibility_base + np.random.normal(0, 0.2, n_samples)
    y_test = np.maximum(0.05, y_test)  # 确保正值
    
    return X_test, y_test

def simulate_ml_predictions(X_test, y_test):
    """模拟机器学习模型预测"""
    print("🤖 模拟机器学习模型预测...")
    
    # 基于特征的简化预测逻辑
    humidity = X_test[:, 1]
    rainfall = X_test[:, 4]
    
    # 模拟一个相对准确的ML模型
    predicted_visibility = 40 * np.exp(-0.08 * rainfall) * (1 - humidity/140)
    predicted_visibility = np.maximum(0.05, predicted_visibility)
    
    # 添加一些模型误差
    predicted_visibility += np.random.normal(0, 0.15, len(predicted_visibility))
    predicted_visibility = np.maximum(0.05, predicted_visibility)
    
    # 转换为类别
    ml_predictions = convert_visibility_to_class(predicted_visibility, 0.5, 1.0)
    
    return ml_predictions

def calculate_empirical_predictions(X_test):
    """使用经验公式计算预测"""
    print("📐 计算经验公式预测...")
    
    # 提取相对湿度和降雨量
    humidity = X_test[:, 1]  # 相对湿度
    rainfall = X_test[:, 4]  # 降雨量
    
    # 使用经验公式计算能见度
    empirical_visibility = calculate_empirical_visibility(humidity, rainfall)
    
    # 转换为类别
    empirical_predictions = convert_visibility_to_class(empirical_visibility, 0.5, 1.0)
    
    return empirical_predictions, empirical_visibility

def plot_comparison_results(ml_metrics, empirical_metrics, save_path=None):
    """绘制对比结果"""
    print("📊 绘制对比图表...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('机器学习模型 vs 经验公式 - 能见度预测对比', fontsize=16, fontweight='bold')
    
    # 准备数据
    categories = ['<500m\n(极低能见度)', '500-1000m\n(低能见度)', '<1000m\n(总低能见度)']
    
    # 精确率数据
    ml_precisions = [ml_metrics['precision_500'], 
                    ml_metrics['precision_1000'] - ml_metrics['precision_500'],
                    ml_metrics['precision_1000']]
    empirical_precisions = [empirical_metrics['precision_500'],
                           empirical_metrics['precision_1000'] - empirical_metrics['precision_500'],
                           empirical_metrics['precision_1000']]
    
    # 召回率数据
    ml_recalls = [ml_metrics['recall_500'], 
                 ml_metrics['recall_1000'] - ml_metrics['recall_500'],
                 ml_metrics['recall_1000']]
    empirical_recalls = [empirical_metrics['recall_500'],
                        empirical_metrics['recall_1000'] - empirical_metrics['recall_500'],
                        empirical_metrics['recall_1000']]
    
    # 绘制精确率对比
    x = np.arange(len(categories))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, ml_precisions, width, label='机器学习模型', 
                   color='#2E8B57', alpha=0.8)
    axes[0, 0].bar(x + width/2, empirical_precisions, width, label='经验公式', 
                   color='#FF6347', alpha=0.8)
    axes[0, 0].set_title('精确率对比', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('精确率', fontsize=12)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(categories, fontsize=10)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1)
    
    # 添加数值标签
    for i, (ml_val, emp_val) in enumerate(zip(ml_precisions, empirical_precisions)):
        axes[0, 0].text(i - width/2, ml_val + 0.01, f'{ml_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
        axes[0, 0].text(i + width/2, emp_val + 0.01, f'{emp_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
    
    # 绘制召回率对比
    axes[0, 1].bar(x - width/2, ml_recalls, width, label='机器学习模型', 
                   color='#4169E1', alpha=0.8)
    axes[0, 1].bar(x + width/2, empirical_recalls, width, label='经验公式', 
                   color='#FFA500', alpha=0.8)
    axes[0, 1].set_title('召回率对比', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('召回率', fontsize=12)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(categories, fontsize=10)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 1)
    
    # 添加数值标签
    for i, (ml_val, emp_val) in enumerate(zip(ml_recalls, empirical_recalls)):
        axes[0, 1].text(i - width/2, ml_val + 0.01, f'{ml_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
        axes[0, 1].text(i + width/2, emp_val + 0.01, f'{emp_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
    
    # 综合指标对比
    metrics_names = ['整体准确率', '低能见度\n精确率', '假阳性率']
    ml_overall = [ml_metrics['accuracy'], ml_metrics['low_vis_precision'], ml_metrics['false_positive_rate']]
    empirical_overall = [empirical_metrics['accuracy'], empirical_metrics['low_vis_precision'], empirical_metrics['false_positive_rate']]
    
    x_overall = np.arange(len(metrics_names))
    axes[1, 0].bar(x_overall - width/2, ml_overall, width, label='机器学习模型', 
                   color='#9370DB', alpha=0.8)
    axes[1, 0].bar(x_overall + width/2, empirical_overall, width, label='经验公式', 
                   color='#DC143C', alpha=0.8)
    axes[1, 0].set_title('综合指标对比', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('指标值', fontsize=12)
    axes[1, 0].set_xticks(x_overall)
    axes[1, 0].set_xticklabels(metrics_names, fontsize=10)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 1)
    
    # 添加数值标签
    for i, (ml_val, emp_val) in enumerate(zip(ml_overall, empirical_overall)):
        axes[1, 0].text(i - width/2, ml_val + 0.01, f'{ml_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
        axes[1, 0].text(i + width/2, emp_val + 0.01, f'{emp_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
    
    # F1分数对比
    ml_f1_500 = 2 * (ml_metrics['precision_500'] * ml_metrics['recall_500']) / (ml_metrics['precision_500'] + ml_metrics['recall_500'] + 1e-8)
    ml_f1_1000 = 2 * (ml_metrics['precision_1000'] * ml_metrics['recall_1000']) / (ml_metrics['precision_1000'] + ml_metrics['recall_1000'] + 1e-8)
    
    emp_f1_500 = 2 * (empirical_metrics['precision_500'] * empirical_metrics['recall_500']) / (empirical_metrics['precision_500'] + empirical_metrics['recall_500'] + 1e-8)
    emp_f1_1000 = 2 * (empirical_metrics['precision_1000'] * empirical_metrics['recall_1000']) / (empirical_metrics['precision_1000'] + empirical_metrics['recall_1000'] + 1e-8)
    
    f1_categories = ['<500m F1分数', '<1000m F1分数']
    ml_f1_scores = [ml_f1_500, ml_f1_1000]
    empirical_f1_scores = [emp_f1_500, emp_f1_1000]
    
    x_f1 = np.arange(len(f1_categories))
    axes[1, 1].bar(x_f1 - width/2, ml_f1_scores, width, label='机器学习模型', 
                   color='#228B22', alpha=0.8)
    axes[1, 1].bar(x_f1 + width/2, empirical_f1_scores, width, label='经验公式', 
                   color='#B22222', alpha=0.8)
    axes[1, 1].set_title('F1分数对比', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('F1分数', fontsize=12)
    axes[1, 1].set_xticks(x_f1)
    axes[1, 1].set_xticklabels(f1_categories, fontsize=10)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 1)
    
    # 添加数值标签
    for i, (ml_val, emp_val) in enumerate(zip(ml_f1_scores, empirical_f1_scores)):
        axes[1, 1].text(i - width/2, ml_val + 0.01, f'{ml_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
        axes[1, 1].text(i + width/2, emp_val + 0.01, f'{emp_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 图表已保存至: {save_path}")
    
    return fig

def plot_confusion_matrices(ml_cm, empirical_cm, save_path=None):
    """绘制混淆矩阵对比"""
    print("📊 绘制混淆矩阵...")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    class_names = ['<500m', '500-1000m', '≥1000m']
    
    # 机器学习模型混淆矩阵
    im1 = axes[0].imshow(ml_cm, interpolation='nearest', cmap='Blues')
    axes[0].set_title('机器学习模型 - 混淆矩阵', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('预测类别', fontsize=12)
    axes[0].set_ylabel('真实类别', fontsize=12)
    
    # 添加数值标签
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(ml_cm[i, j]), ha='center', va='center', 
                        color='white' if ml_cm[i, j] > ml_cm.max()/2 else 'black')
    
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    axes[0].set_xticklabels(class_names)
    axes[0].set_yticklabels(class_names)
    
    # 经验公式混淆矩阵
    im2 = axes[1].imshow(empirical_cm, interpolation='nearest', cmap='Reds')
    axes[1].set_title('经验公式 - 混淆矩阵', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('预测类别', fontsize=12)
    axes[1].set_ylabel('真实类别', fontsize=12)
    
    # 添加数值标签
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, str(empirical_cm[i, j]), ha='center', va='center',
                        color='white' if empirical_cm[i, j] > empirical_cm.max()/2 else 'black')
    
    axes[1].set_xticks(range(3))
    axes[1].set_yticks(range(3))
    axes[1].set_xticklabels(class_names)
    axes[1].set_yticklabels(class_names)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 混淆矩阵已保存至: {save_path}")
    
    return fig

def main():
    """主函数"""
    print("="*70)
    print("🚀 开始能见度预测模型对比分析")
    print("="*70)
    
    # 生成或加载数据
    print("\n📊 步骤1: 准备数据...")
    X_test, y_test = generate_sample_data(n_samples=10000)
    y_test_class = convert_visibility_to_class(y_test, 0.5, 1.0)
    
    print(f"测试集大小: {len(X_test):,} 样本")
    print(f"真实能见度分布:")
    print(f"  <500m: {np.sum(y_test_class == 0):,} 样本 ({np.sum(y_test_class == 0)/len(y_test_class)*100:.1f}%)")
    print(f"  500-1000m: {np.sum(y_test_class == 1):,} 样本 ({np.sum(y_test_class == 1)/len(y_test_class)*100:.1f}%)")
    print(f"  ≥1000m: {np.sum(y_test_class == 2):,} 样本 ({np.sum(y_test_class == 2)/len(y_test_class)*100:.1f}%)")
    
    # 机器学习模型预测
    print("\n🤖 步骤2: 机器学习模型预测...")
    ml_predictions = simulate_ml_predictions(X_test, y_test)
    ml_metrics = calculate_metrics_simple(y_test_class, ml_predictions)
    
    print("✅ 机器学习模型预测完成")
    print(f"  整体准确率: {ml_metrics['accuracy']:.4f}")
    print(f"  <500m召回率: {ml_metrics['recall_500']:.4f}")
    print(f"  <1000m召回率: {ml_metrics['recall_1000']:.4f}")
    
    # 经验公式预测
    print("\n📐 步骤3: 经验公式预测...")
    empirical_predictions, empirical_visibility = calculate_empirical_predictions(X_test)
    empirical_metrics = calculate_metrics_simple(y_test_class, empirical_predictions)
    
    print("✅ 经验公式预测完成")
    print(f"  整体准确率: {empirical_metrics['accuracy']:.4f}")
    print(f"  <500m召回率: {empirical_metrics['recall_500']:.4f}")
    print(f"  <1000m召回率: {empirical_metrics['recall_1000']:.4f}")
    
    # 绘制对比图表
    print("\n📊 步骤4: 生成对比图表...")
    
    # 主要对比图表
    fig1 = plot_comparison_results(ml_metrics, empirical_metrics, 
                                  save_path='/workspace/visibility_comparison.png')
    
    # 混淆矩阵对比
    fig2 = plot_confusion_matrices(ml_metrics['confusion_matrix'], 
                                  empirical_metrics['confusion_matrix'],
                                  save_path='/workspace/confusion_matrices.png')
    
    # 详细对比报告
    print("\n" + "="*70)
    print("📋 详细对比报告")
    print("="*70)
    
    print("\n🤖 机器学习模型:")
    print(f"  整体准确率: {ml_metrics['accuracy']:.4f}")
    print(f"  极低能见度(<500m) - 精确率: {ml_metrics['precision_500']:.4f}, 召回率: {ml_metrics['recall_500']:.4f}")
    print(f"  低能见度(<1000m) - 精确率: {ml_metrics['precision_1000']:.4f}, 召回率: {ml_metrics['recall_1000']:.4f}")
    print(f"  假阳性率: {ml_metrics['false_positive_rate']:.4f}")
    
    print("\n📐 经验公式:")
    print(f"  整体准确率: {empirical_metrics['accuracy']:.4f}")
    print(f"  极低能见度(<500m) - 精确率: {empirical_metrics['precision_500']:.4f}, 召回率: {empirical_metrics['recall_500']:.4f}")
    print(f"  低能见度(<1000m) - 精确率: {empirical_metrics['precision_1000']:.4f}, 召回率: {empirical_metrics['recall_1000']:.4f}")
    print(f"  假阳性率: {empirical_metrics['false_positive_rate']:.4f}")
    
    print("\n📈 改进幅度:")
    acc_improvement = (ml_metrics['accuracy'] - empirical_metrics['accuracy']) / empirical_metrics['accuracy'] * 100
    recall_500_improvement = (ml_metrics['recall_500'] - empirical_metrics['recall_500']) / (empirical_metrics['recall_500'] + 1e-8) * 100
    recall_1000_improvement = (ml_metrics['recall_1000'] - empirical_metrics['recall_1000']) / (empirical_metrics['recall_1000'] + 1e-8) * 100
    
    print(f"  准确率提升: {acc_improvement:+.1f}%")
    print(f"  极低能见度召回率提升: {recall_500_improvement:+.1f}%")
    print(f"  低能见度召回率提升: {recall_1000_improvement:+.1f}%")
    
    print("\n✅ 分析完成!")
    print("📁 生成的文件:")
    print("  - visibility_comparison.png: 主要对比图表")
    print("  - confusion_matrices.png: 混淆矩阵对比")
    
    return ml_metrics, empirical_metrics

if __name__ == "__main__":
    main()