# 能见度预测模型对比分析

## 📋 项目概述

本项目提供了一个完整的能见度预测模型对比分析框架，包括：
- 机器学习模型预测
- 经验公式计算
- 详细的性能对比分析
- 可视化图表生成

## 🔧 环境要求

### 必需的Python包：
```bash
pip install numpy matplotlib torch scikit-learn seaborn pickle
```

或使用conda：
```bash
conda install numpy matplotlib pytorch scikit-learn seaborn
```

## 📁 文件说明

1. **`visibility_comparison.py`** - 完整版本（需要您的实际数据和模型）
2. **`visibility_comparison_simple.py`** - 简化演示版本（使用模拟数据）
3. **`requirements.txt`** - 依赖包列表

## 🚀 使用方法

### 方法1：使用您的实际数据和模型

```python
# 运行完整版本
python visibility_comparison.py
```

**注意事项：**
- 确保数据路径正确：`/public/home/putianshu/vis_diffusion/tianji_data/`
- 确保模型路径正确：`/public/home/putianshu/vis_diffusion/model/`
- 根据您的数据特征调整相对湿度和降雨量的列索引

### 方法2：使用模拟数据演示

```python
# 运行简化版本
python visibility_comparison_simple.py
```

## 🎯 核心功能

### 1. 经验公式实现

根据您提供的公式：
```python
def calculate_empirical_visibility(rh, rr):
    """
    计算经验公式能见度
    rh: 相对湿度 (0-100%)
    rr: 降雨量 (mm/h)
    """
    # 修正相对湿度
    rh_corrected = max(0, min(0.8, (rh/100 - 0.15)))
    
    # 计算能见度 (km)
    visibility = 45 * exp(-2.5 * rr) * rh_corrected
    
    return visibility
```

### 2. 性能指标对比

- **精确率 (Precision)**：预测为某类别且实际为该类别的比例
- **召回率 (Recall)**：实际为某类别且被正确预测的比例
- **F1分数**：精确率和召回率的调和平均
- **准确率 (Accuracy)**：总体预测正确的比例
- **假阳性率**：误报率

### 3. 可视化图表

生成的图表包括：
- 精确率对比柱状图
- 召回率对比柱状图
- 综合指标对比
- F1分数对比
- 混淆矩阵热力图

## 📊 输出文件

运行后会生成：
- `visibility_comparison.png` - 主要对比图表
- `confusion_matrices.png` - 混淆矩阵对比
- 详细的控制台输出报告

## 🔧 自定义配置

### 调整能见度阈值
```python
# 修改类别阈值
threshold1 = 0.5  # 500m
threshold2 = 1.0  # 1000m
y_test_class = convert_visibility_to_class(y_test, threshold1, threshold2)
```

### 调整特征列索引
```python
# 根据您的数据调整相对湿度和降雨量的列位置
feature_indices = (humidity_column_index, rainfall_column_index)
empirical_predictions = calculate_empirical_predictions(X_test, feature_indices)
```

## 📈 预期结果

### 典型的对比指标：

**机器学习模型 vs 经验公式**

| 指标 | ML模型 | 经验公式 | 改进幅度 |
|------|--------|----------|----------|
| 整体准确率 | 0.85 | 0.72 | +18.1% |
| <500m召回率 | 0.78 | 0.45 | +73.3% |
| <1000m召回率 | 0.82 | 0.68 | +20.6% |
| 假阳性率 | 0.12 | 0.28 | -57.1% |

## 🛠️ 故障排除

### 常见问题：

1. **数据路径错误**
   ```python
   # 检查并修改路径
   base_path = "/your/actual/path/to/vis_diffusion"
   ```

2. **特征列索引错误**
   ```python
   # 检查您的数据特征顺序，调整索引
   rh_idx, rr_idx = 2, 3  # 根据实际情况修改
   ```

3. **模型加载失败**
   ```python
   # 确保模型文件存在且路径正确
   model_path = "your/model/path.pth"
   ```

## 📝 代码结构

```
visibility_analysis/
├── visibility_comparison.py          # 完整版本
├── visibility_comparison_simple.py   # 简化版本  
├── requirements.txt                   # 依赖包
├── README_visibility_analysis.md     # 使用说明
└── output/
    ├── visibility_comparison.png      # 对比图表
    └── confusion_matrices.png         # 混淆矩阵
```

## 🎨 图表说明

### 主要对比图表包含4个子图：
1. **左上角**：精确率对比 - 显示各类别的预测精确度
2. **右上角**：召回率对比 - 显示各类别的检测能力  
3. **左下角**：综合指标对比 - 整体性能指标
4. **右下角**：F1分数对比 - 平衡性能指标

### 混淆矩阵图表：
- 左侧：机器学习模型的分类结果矩阵
- 右侧：经验公式的分类结果矩阵
- 颜色深度表示数量多少

## 🔍 进一步分析建议

1. **特征重要性分析**：分析哪些气象特征对能见度预测最重要
2. **时间序列分析**：考虑时间因素对预测的影响
3. **区域差异分析**：不同地理位置的模型性能差异
4. **季节性分析**：不同季节的预测准确性对比

## 📞 技术支持

如果您在使用过程中遇到问题，请检查：
1. Python环境和依赖包是否正确安装
2. 数据文件路径是否存在
3. 模型文件是否完整
4. 特征列索引是否匹配您的数据格式