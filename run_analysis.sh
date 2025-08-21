#!/bin/bash

# 能见度预测对比分析运行脚本

echo "======================================"
echo "🚀 能见度预测模型对比分析"
echo "======================================"

# 检查Python环境
echo "📋 检查Python环境..."
if command -v python3 &> /dev/null; then
    echo "✅ Python3 可用: $(python3 --version)"
else
    echo "❌ Python3 未找到"
    exit 1
fi

# 检查必要的包
echo "📦 检查必要的Python包..."
python3 -c "
import sys
missing_packages = []

try:
    import numpy
    print('✅ numpy 可用')
except ImportError:
    missing_packages.append('numpy')
    print('❌ numpy 缺失')

try:
    import matplotlib
    print('✅ matplotlib 可用')
except ImportError:
    missing_packages.append('matplotlib')
    print('❌ matplotlib 缺失')

try:
    import torch
    print('✅ torch 可用')
except ImportError:
    missing_packages.append('torch')
    print('⚠️  torch 缺失 (将使用模拟数据)')

try:
    import sklearn
    print('✅ scikit-learn 可用')
except ImportError:
    missing_packages.append('scikit-learn')
    print('⚠️  scikit-learn 缺失 (将使用简化指标)')

if 'numpy' in missing_packages or 'matplotlib' in missing_packages:
    print('\\n❌ 缺少必要的包，请安装:')
    for pkg in missing_packages:
        print(f'   pip install {pkg}')
    sys.exit(1)
"

if [ $? -ne 0 ]; then
    echo "❌ 环境检查失败"
    exit 1
fi

echo ""
echo "🎯 选择运行模式:"
echo "1. 完整版本 (使用您的实际数据和模型)"
echo "2. 简化版本 (使用模拟数据演示)"

read -p "请选择 [1/2]: " choice

case $choice in
    1)
        echo "🚀 运行完整版本..."
        if [ -f "visibility_comparison.py" ]; then
            python3 visibility_comparison.py
        else
            echo "❌ 文件 visibility_comparison.py 不存在"
            exit 1
        fi
        ;;
    2)
        echo "🚀 运行简化版本..."
        if [ -f "visibility_comparison_simple.py" ]; then
            python3 visibility_comparison_simple.py
        else
            echo "❌ 文件 visibility_comparison_simple.py 不存在"
            exit 1
        fi
        ;;
    *)
        echo "❌ 无效选择"
        exit 1
        ;;
esac

echo ""
echo "✅ 分析完成!"
echo "📁 生成的文件:"
if [ -f "visibility_comparison.png" ]; then
    echo "   - visibility_comparison.png"
fi
if [ -f "confusion_matrices.png" ]; then
    echo "   - confusion_matrices.png"
fi
if [ -f "confusion_matrices_comparison.png" ]; then
    echo "   - confusion_matrices_comparison.png"
fi

echo ""
echo "📖 查看详细说明: README_visibility_analysis.md"