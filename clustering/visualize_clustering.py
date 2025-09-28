#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
聚类效果可视化脚本
支持指定聚类数量，绘制聚类结果图
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入聚类算法
from k_means.basic_kmeans import BasicKMeans
from k_means.modern_kmeans import ModernKMeans
from k_prototypes.k_prototypes import KPrototypes
from k_modes.k_modes import KModes

# 导入特征选择模块
from data_processing.channel_feature_selection import ChannelFeatureSelector
from data_processing.data_preprocessing import DataPreprocessor

def load_data():
    """加载特征筛选后的数据"""
    print("🔄 正在加载数据...")
    
    try:
        # 加载数据
        selector = ChannelFeatureSelector()
        selector.load_data('../select.xlsx', '../channel.xlsx')
        
        # 数据预处理和编码
        print("  数据预处理和编码...")
        selector.preprocess_data()
        selector.encode_features()
        
        # 执行特征选择
        print("  执行特征选择...")
        selection_results = selector.select_features()
        
        if selection_results is None:
            print("❌ 特征选择失败，使用原始数据")
            preprocessor = DataPreprocessor()
            preprocessor.load_data('../select.xlsx', '../channel.xlsx')
            X, processed_df = preprocessor.get_processed_data()
            return processed_df
        
        # 获取筛选后的数据
        print("  获取筛选后的数据...")
        X_selected, selected_feature_names = selector.get_selected_data()
        
        if X_selected is None:
            print("❌ 无法获取筛选后数据，使用原始数据")
            preprocessor = DataPreprocessor()
            preprocessor.load_data('../select.xlsx', '../channel.xlsx')
            X, processed_df = preprocessor.get_processed_data()
            return processed_df
        
        # 将筛选后的数据转换为DataFrame
        filtered_data = pd.DataFrame(X_selected, columns=selected_feature_names)
        print(f"  ✅ 筛选后数据加载完成，形状: {filtered_data.shape}")
        return filtered_data
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None

def prepare_data(data):
    """准备聚类数据"""
    print("🔄 正在准备聚类数据...")
    
    # 处理缺失值
    data_clean = data.copy()
    
    # 分离数值和分类特征
    numerical_cols = data_clean.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = data_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"  数值特征: {len(numerical_cols)} 个")
    print(f"  分类特征: {len(categorical_cols)} 个")
    
    # 处理数值特征
    if numerical_cols:
        imputer = SimpleImputer(strategy='median')
        data_clean[numerical_cols] = imputer.fit_transform(data_clean[numerical_cols])
        scaler = StandardScaler()
        data_clean[numerical_cols] = scaler.fit_transform(data_clean[numerical_cols])
    
    # 处理分类特征
    if categorical_cols:
        for col in categorical_cols:
            le = LabelEncoder()
            data_clean[col] = le.fit_transform(data_clean[col].astype(str))
    
    print(f"  ✅ 数据准备完成，最终特征数: {data_clean.shape[1]}")
    return data_clean, numerical_cols, categorical_cols

def run_clustering_algorithm(algorithm_name, data, n_clusters, numerical_cols, categorical_cols):
    """运行指定的聚类算法"""
    print(f"\n🔍 运行 {algorithm_name} 聚类算法...")
    print(f"  指定聚类数: {n_clusters}")
    
    try:
        if algorithm_name == "BasicKMeans":
            model = BasicKMeans(n_clusters=n_clusters, random_state=42)
            model.fit(data)
            labels = model.labels_
            metrics = model.evaluate(data)
            
        elif algorithm_name == "ModernKMeans":
            model = ModernKMeans(n_clusters=n_clusters, random_state=42)
            model.fit(data)
            labels = model.labels_
            metrics = model.evaluate(data)
            
        elif algorithm_name == "KPrototypes":
            if len(numerical_cols) > 0 and len(categorical_cols) > 0:
                model = KPrototypes(n_clusters=n_clusters, random_state=42)
                model.fit(data, numerical_cols, categorical_cols)
                labels = model.labels_
                metrics = model.evaluate(data)
            else:
                print("  ❌ KPrototypes需要数值和分类特征")
                return None, None
                
        elif algorithm_name == "KModes":
            if len(categorical_cols) > 0:
                model = KModes(n_clusters=n_clusters, random_state=42)
                model.fit(data[categorical_cols])
                labels = model.labels_
                metrics = model.evaluate(data[categorical_cols])
            else:
                print("  ❌ KModes需要分类特征")
                return None, None
        else:
            print(f"  ❌ 不支持的算法: {algorithm_name}")
            return None, None
            
        print(f"  ✅ {algorithm_name} 聚类完成")
        print(f"    轮廓系数: {metrics['silhouette_score']:.4f}")
        print(f"    CH指数: {metrics['calinski_harabasz_score']:.1f}")
        print(f"    DB指数: {metrics['davies_bouldin_score']:.4f}")
        
        return labels, metrics
        
    except Exception as e:
        print(f"  ❌ {algorithm_name} 聚类失败: {e}")
        return None, None

def plot_clustering_results(data, labels, metrics, algorithm_name, n_clusters, save_path=None):
    """绘制聚类结果图"""
    print(f"🎨 绘制 {algorithm_name} 聚类结果图...")
    
    # 使用PCA降维到2D进行可视化
    pca = PCA(n_components=2, random_state=42)
    data_2d = pca.fit_transform(data)
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 左图：聚类结果散点图
    scatter = ax1.scatter(data_2d[:, 0], data_2d[:, 1], c=labels, cmap='viridis', alpha=0.7, s=20)
    ax1.set_title(f'{algorithm_name} 聚类结果\n轮廓系数: {metrics["silhouette_score"]:.3f}\nCH: {metrics["calinski_harabasz_score"]:.1f}\nDB: {metrics["davies_bouldin_score"]:.3f}')
    ax1.set_xlabel('PC1')
    ax1.set_ylabel('PC2')
    plt.colorbar(scatter, ax=ax1)
    
    # 右图：聚类分布直方图
    unique_labels, counts = np.unique(labels, return_counts=True)
    bars = ax2.bar(unique_labels, counts, color=plt.cm.viridis(np.linspace(0, 1, len(unique_labels))))
    ax2.set_title(f'聚类分布\n总样本数: {len(labels)}')
    ax2.set_xlabel('聚类标签')
    ax2.set_ylabel('样本数量')
    
    # 在柱状图上添加数值
    for bar, count in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✅ 图片已保存: {save_path}")
    
    plt.show()
    
    return fig

def main():
    """主函数"""
    print("🍇 聚类效果可视化工具")
    print("=" * 50)
    
    # 加载数据
    data = load_data()
    if data is None:
        print("❌ 数据加载失败，程序退出")
        return
    
    # 准备数据
    data_clean, numerical_cols, categorical_cols = prepare_data(data)
    
    # 显示可用算法
    print("\n📋 可用的聚类算法:")
    print("1. BasicKMeans - 基础K-Means算法")
    print("2. ModernKMeans - 现代K-Means算法")
    print("3. KPrototypes - K-Prototypes混合聚类")
    print("4. KModes - K-Modes分类聚类")
    
    # 用户选择算法
    while True:
        try:
            choice = input("\n请选择算法 (1-4): ").strip()
            algorithm_map = {
                '1': 'BasicKMeans',
                '2': 'ModernKMeans', 
                '3': 'KPrototypes',
                '4': 'KModes'
            }
            if choice in algorithm_map:
                algorithm_name = algorithm_map[choice]
                break
            else:
                print("❌ 请输入1-4之间的数字")
        except KeyboardInterrupt:
            print("\n程序退出")
            return
    
    # 用户指定聚类数量
    while True:
        try:
            n_clusters = int(input(f"\n请指定 {algorithm_name} 的聚类数量 (2-10): "))
            if 2 <= n_clusters <= 10:
                break
            else:
                print("❌ 聚类数量必须在2-10之间")
        except ValueError:
            print("❌ 请输入有效的数字")
        except KeyboardInterrupt:
            print("\n程序退出")
            return
    
    # 运行聚类算法
    labels, metrics = run_clustering_algorithm(
        algorithm_name, data_clean, n_clusters, numerical_cols, categorical_cols
    )
    
    if labels is None:
        print("❌ 聚类失败，程序退出")
        return
    
    # 绘制结果图
    save_path = f"{algorithm_name.lower()}_clustering_results.png"
    fig = plot_clustering_results(data_clean, labels, metrics, algorithm_name, n_clusters, save_path)
    
    # 显示详细结果
    print(f"\n📊 {algorithm_name} 聚类结果总结:")
    print(f"  聚类数量: {n_clusters}")
    print(f"  轮廓系数: {metrics['silhouette_score']:.4f}")
    print(f"  CH指数: {metrics['calinski_harabasz_score']:.1f}")
    print(f"  DB指数: {metrics['davies_bouldin_score']:.4f}")
    print(f"  样本总数: {len(labels)}")
    
    # 显示每个聚类的样本数
    unique_labels, counts = np.unique(labels, return_counts=True)
    print(f"\n📈 各聚类样本分布:")
    for label, count in zip(unique_labels, counts):
        percentage = count / len(labels) * 100
        print(f"  聚类 {label}: {count} 个样本 ({percentage:.1f}%)")
    
    print(f"\n🎉 聚类可视化完成！")
    print(f"  结果图片: {save_path}")

if __name__ == "__main__":
    main()


