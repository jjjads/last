#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最优聚类数量分析脚本
生成肘部法则和轮廓系数分析图
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入特征选择模块
from data_processing.channel_feature_selection import ChannelFeatureSelector

def load_filtered_data():
    """加载特征筛选后的数据"""
    print("🔄 加载特征筛选后的数据...")
    
    try:
        selector = ChannelFeatureSelector()
        selector.load_data('../../select.xlsx', '../../channel.xlsx')
        selector.preprocess_data()
        selector.encode_features()
        selector.select_features()
        
        X_selected, selected_feature_names = selector.get_selected_data()
        if X_selected is None:
            print("❌ 无法获取筛选后数据")
            return None
            
        data = pd.DataFrame(X_selected, columns=selected_feature_names)
        print(f"✅ 数据加载完成，形状: {data.shape}")
        return data
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None

def prepare_data(data):
    """准备聚类数据"""
    print("🔄 准备聚类数据...")
    
    # 处理缺失值
    data_clean = data.copy()
    
    # 检查缺失值
    missing_count = data_clean.isnull().sum().sum()
    print(f"  发现缺失值: {missing_count} 个")
    
    if missing_count > 0:
        print("  处理缺失值...")
        # 对于数值列，用中位数填充
        numeric_cols = data_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if data_clean[col].isnull().any():
                median_val = data_clean[col].median()
                data_clean[col] = data_clean[col].fillna(median_val)
                print(f"    {col}: 用中位数 {median_val:.2f} 填充")
        
        # 对于非数值列，用众数填充
        non_numeric_cols = data_clean.select_dtypes(exclude=[np.number]).columns
        for col in non_numeric_cols:
            if data_clean[col].isnull().any():
                mode_val = data_clean[col].mode().iloc[0] if not data_clean[col].mode().empty else 0
                data_clean[col] = data_clean[col].fillna(mode_val)
                print(f"    {col}: 用众数 {mode_val} 填充")
    
    # 确保所有数据都是数值型
    for col in data_clean.columns:
        if data_clean[col].dtype == 'object':
            data_clean[col] = pd.to_numeric(data_clean[col], errors='coerce')
    
    # 再次检查并处理任何剩余的NaN
    if data_clean.isnull().any().any():
        print("  处理剩余的NaN值...")
        data_clean = data_clean.fillna(0)
    
    # 标准化
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_clean)
    
    # 最终检查
    if np.isnan(data_scaled).any():
        print("  ⚠️ 警告：标准化后仍有NaN值，用0替换")
        data_scaled = np.nan_to_num(data_scaled, nan=0.0)
    
    print(f"✅ 数据准备完成，最终特征数: {data_scaled.shape[1]}")
    print(f"  数据范围: [{data_scaled.min():.2f}, {data_scaled.max():.2f}]")
    return data_scaled, data_clean

def calculate_elbow_and_silhouette(data_scaled, data_original, max_k=8):
    """计算肘部法则和轮廓系数"""
    print(f"🔍 计算肘部法则和轮廓系数 (k=2到{max_k})...")
    
    k_range = range(2, max_k + 1)
    inertias = []
    silhouette_scores = []
    
    for k in k_range:
        print(f"  计算 k={k}...")
        
        # K-Means聚类（使用标准化数据）
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(data_scaled)
        
        # 计算WCSS (肘部法则)
        inertias.append(kmeans.inertia_)
        
        # 计算轮廓系数（使用原始数据）
        labels = kmeans.labels_
        silhouette = silhouette_score(data_original, labels)
        silhouette_scores.append(silhouette)
        
        print(f"    WCSS: {kmeans.inertia_:.0f}, 轮廓系数: {silhouette:.4f}")
    
    return k_range, inertias, silhouette_scores

def plot_optimal_clusters(k_range, inertias, silhouette_scores, save_path=None):
    """绘制最优聚类数量分析图"""
    print("🎨 绘制最优聚类数量分析图...")
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 左图：肘部法则 (WCSS)
    ax1.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_title('WCSS (肘部法则)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('聚类数量', fontsize=12)
    ax1.set_ylabel('WCSS', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(k_range)
    
    # 添加数值标签
    for i, (k, inertia) in enumerate(zip(k_range, inertias)):
        ax1.annotate(f'{inertia:.0f}', (k, inertia), 
                    textcoords="offset points", xytext=(0,10), ha='center')
    
    # 右图：轮廓系数
    ax2.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    ax2.set_title('轮廓系数分析', fontsize=14, fontweight='bold')
    ax2.set_xlabel('聚类数量', fontsize=12)
    ax2.set_ylabel('Score', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(k_range)
    
    # 添加数值标签
    for i, (k, score) in enumerate(zip(k_range, silhouette_scores)):
        ax2.annotate(f'{score:.3f}', (k, score), 
                    textcoords="offset points", xytext=(0,10), ha='center')
    
    # 高亮最佳k值
    best_silhouette_k = k_range[np.argmax(silhouette_scores)]
    best_silhouette_score = max(silhouette_scores)
    
    ax2.axvline(x=best_silhouette_k, color='red', linestyle='--', alpha=0.7)
    ax2.text(best_silhouette_k, best_silhouette_score, 
             f'最佳: k={best_silhouette_k}\n轮廓系数: {best_silhouette_score:.3f}',
             ha='center', va='bottom', fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 图片已保存: {save_path}")
    
    plt.show()
    
    return best_silhouette_k, best_silhouette_score

def analyze_optimal_k(k_range, inertias, silhouette_scores):
    """分析最优聚类数量"""
    print(f"\n📊 最优聚类数量分析:")
    print("=" * 50)
    
    # 轮廓系数分析
    best_silhouette_idx = np.argmax(silhouette_scores)
    best_silhouette_k = k_range[best_silhouette_idx]
    best_silhouette_score = silhouette_scores[best_silhouette_idx]
    
    print(f"🎯 轮廓系数分析:")
    print(f"  最佳聚类数: {best_silhouette_k}")
    print(f"  最高轮廓系数: {best_silhouette_score:.4f}")
    
    # 肘部法则分析
    print(f"\n📈 肘部法则分析:")
    print(f"  WCSS变化趋势:")
    for i, (k, inertia) in enumerate(zip(k_range, inertias)):
        if i > 0:
            reduction = inertias[i-1] - inertia
            print(f"    k={k}: WCSS={inertia:.0f} (减少: {reduction:.0f})")
        else:
            print(f"    k={k}: WCSS={inertia:.0f}")
    
    # 推荐
    print(f"\n🏆 推荐结果:")
    print(f"  轮廓系数推荐: k={best_silhouette_k} (轮廓系数: {best_silhouette_score:.4f})")
    
    # 显示所有k值的详细结果
    print(f"\n📋 详细结果表:")
    print(f"{'聚类数':<8} {'WCSS':<12} {'轮廓系数':<10} {'推荐'}")
    print("-" * 45)
    
    for k, inertia, silhouette in zip(k_range, inertias, silhouette_scores):
        recommendation = "⭐" if k == best_silhouette_k else ""
        print(f"{k:<8} {inertia:<12.0f} {silhouette:<10.4f} {recommendation}")

def main():
    """主函数"""
    print("🍇 最优聚类数量分析工具")
    print("=" * 50)
    
    # 加载数据
    data = load_filtered_data()
    if data is None:
        print("❌ 数据加载失败，程序退出")
        return
    
    # 准备数据
    data_scaled, data_original = prepare_data(data)
    
    # 计算肘部法则和轮廓系数
    k_range, inertias, silhouette_scores = calculate_elbow_and_silhouette(data_scaled, data_original, max_k=8)
    
    # 绘制分析图
    save_path = "optimal_clusters_analysis.png"
    best_k, best_score = plot_optimal_clusters(k_range, inertias, silhouette_scores, save_path)
    
    # 分析结果
    analyze_optimal_k(k_range, inertias, silhouette_scores)
    
    print(f"\n🎉 分析完成！")
    print(f"  推荐聚类数: {best_k}")
    print(f"  最佳轮廓系数: {best_score:.4f}")
    print(f"  结果图片: {save_path}")

if __name__ == "__main__":
    main()
