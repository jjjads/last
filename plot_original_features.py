#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘制原始特征（独热编码前）的重要性得分图
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_processing.channel_feature_selection import ChannelFeatureSelector
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def get_original_features_importance():
    """
    获取原始特征（独热编码前）的重要性得分
    """
    print("🔄 获取原始特征重要性得分...")
    
    # 1. 执行特征选择
    selector = ChannelFeatureSelector()
    selector.load_data('select.xlsx', 'channel.xlsx')
    selector.preprocess_data()
    selector.encode_features()
    results = selector.select_features()
    
    if results is None:
        print("❌ 特征选择失败")
        return None
    
    # 2. 获取所有特征重要性
    all_importance = results['original_feature_importance']
    print(f"   总特征数: {len(all_importance)}")
    
    # 3. 过滤出原始特征（独热编码前的特征）
    print("   过滤独热编码后的特征...")
    original_features_importance = {}
    
    for feature, importance in all_importance.items():
        # 检查是否是独热编码后的特征（包含下划线）
        if '_' not in feature:
            # 直接是原始特征
            original_features_importance[feature] = importance
        else:
            # 是独热编码后的特征，提取原始特征名
            original_feature = feature.split('_')[0]
            if original_feature not in original_features_importance:
                original_features_importance[original_feature] = importance
            else:
                # 如果原始特征已存在，取最大值（因为可能有多个编码列）
                original_features_importance[original_feature] = max(
                    original_features_importance[original_feature], importance
                )
    
    print(f"   原始特征数: {len(original_features_importance)}")
    return original_features_importance

def plot_top30_original_features(save_path='result/top30_original_features.png'):
    """
    绘制前30个原始特征的重要性得分图
    
    Parameters:
    -----------
    save_path : str, default='result/top30_original_features.png'
        保存图片的路径
    """
    print("📊 绘制原始特征前30个的重要性得分图")
    print("="*60)
    
    try:
        # 1. 获取原始特征重要性
        print("1. 获取原始特征重要性...")
        original_importance = get_original_features_importance()
        
        if original_importance is None:
            print("❌ 获取原始特征重要性失败")
            return False
        
        # 2. 按重要性排序，取前30个
        print("2. 按重要性排序，取前30个...")
        sorted_features = sorted(original_importance.items(), key=lambda x: x[1], reverse=True)
        top30_features = sorted_features[:30]
        
        print(f"   ✅ 前30个原始特征:")
        for i, (feature, importance) in enumerate(top30_features, 1):
            print(f"   {i:2d}. {feature}: {importance:.4f}")
        
        # 3. 创建图表
        print("3. 创建图表...")
        
        # 准备数据
        features = [item[0] for item in top30_features]
        importances = [item[1] for item in top30_features]
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(15, 10))
        
        # 绘制水平条形图
        bars = ax.barh(range(len(features)), importances, 
                      color='steelblue', alpha=0.7, edgecolor='navy', linewidth=0.5)
        
        # 设置标签
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('重要性得分', fontsize=12, fontweight='bold')
        ax.set_ylabel('原始特征名称', fontsize=12, fontweight='bold')
        ax.set_title('原始特征（独热编码前）前30个的重要性得分', fontsize=14, fontweight='bold', pad=20)
        
        # 添加数值标签
        for i, (bar, importance) in enumerate(zip(bars, importances)):
            ax.text(importance + 0.001, i, f'{importance:.4f}', 
                   va='center', ha='left', fontsize=9, fontweight='bold')
        
        # 添加网格
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        
        # 调整布局
        plt.tight_layout()
        
        # 4. 保存图片
        print("4. 保存图片...")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"   ✅ 图片已保存: {save_path}")
        
        # 5. 显示统计信息
        print("\n5. 统计信息:")
        print(f"   最高得分: {max(importances):.4f}")
        print(f"   最低得分: {min(importances):.4f}")
        print(f"   平均得分: {np.mean(importances):.4f}")
        print(f"   标准差: {np.std(importances):.4f}")
        
        # 6. 显示图表
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"❌ 绘制失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def plot_all_original_features(save_path='result/all_original_features.png'):
    """
    绘制所有原始特征的重要性得分图
    
    Parameters:
    -----------
    save_path : str, default='result/all_original_features.png'
        保存图片的路径
    """
    print("📊 绘制所有原始特征的重要性得分图")
    print("="*60)
    
    try:
        # 1. 获取原始特征重要性
        print("1. 获取原始特征重要性...")
        original_importance = get_original_features_importance()
        
        if original_importance is None:
            print("❌ 获取原始特征重要性失败")
            return False
        
        # 2. 按重要性排序
        print("2. 按重要性排序...")
        sorted_features = sorted(original_importance.items(), key=lambda x: x[1], reverse=True)
        
        print(f"   ✅ 所有原始特征 ({len(sorted_features)}个):")
        for i, (feature, importance) in enumerate(sorted_features, 1):
            print(f"   {i:2d}. {feature}: {importance:.4f}")
        
        # 3. 创建图表
        print("3. 创建图表...")
        
        # 准备数据
        features = [item[0] for item in sorted_features]
        importances = [item[1] for item in sorted_features]
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(15, 12))
        
        # 绘制水平条形图
        bars = ax.barh(range(len(features)), importances, 
                      color='steelblue', alpha=0.7, edgecolor='navy', linewidth=0.5)
        
        # 设置标签
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('重要性得分', fontsize=12, fontweight='bold')
        ax.set_ylabel('原始特征名称', fontsize=12, fontweight='bold')
        ax.set_title('重要性得分', fontsize=14, fontweight='bold', pad=20)
        
        # 添加数值标签
        for i, (bar, importance) in enumerate(zip(bars, importances)):
            ax.text(importance + 0.001, i, f'{importance:.4f}', 
                   va='center', ha='left', fontsize=9, fontweight='bold')
        
        # 添加网格
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        
        # 调整布局
        plt.tight_layout()
        
        # 4. 保存图片
        print("4. 保存图片...")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"   ✅ 图片已保存: {save_path}")
        
        # 5. 显示统计信息
        print("\n5. 统计信息:")
        print(f"   最高得分: {max(importances):.4f}")
        print(f"   最低得分: {min(importances):.4f}")
        print(f"   平均得分: {np.mean(importances):.4f}")
        print(f"   标准差: {np.std(importances):.4f}")
        
        # 6. 显示图表
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"❌ 绘制失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("📊 绘制原始特征的重要性得分图")
    print("="*60)
    print("说明：此脚本只显示独热编码前的原始特征，")
    print("不显示独热编码后的特征（如'常居地_华东'、'常居地_华北'等）")
    
    # 创建前30个特征的图表
    print("\n1. 创建前30个特征的图表...")
    success1 = plot_top30_original_features()
    
    if success1:
        print("\n2. 创建所有特征的图表...")
        success2 = plot_all_original_features()
        
        if success2:
            print(f"\n🎉 图表创建完成!")
            print(f"📁 前30个特征: result/top30_original_features.png")
            print(f"📁 所有特征: result/all_original_features.png")
        else:
            print(f"\n❌ 所有特征图表创建失败!")
    else:
        print(f"\n❌ 前30个特征图表创建失败!")

if __name__ == "__main__":
    main()
