#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
随机种子优化脚本
通过网格搜索找到最佳的随机种子
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入特征选择模块
from data_processing.channel_feature_selection import ChannelFeatureSelector

def load_data():
    """加载数据"""
    print("🔄 正在加载数据...")
    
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
    print("🔄 正在准备聚类数据...")
    
    data_clean = data.copy()
    data_clean = data_clean.fillna(data_clean.median())
    
    # 确保数值型
    for col in data_clean.columns:
        if data_clean[col].dtype == 'object':
            data_clean[col] = pd.to_numeric(data_clean[col], errors='coerce')
    
    data_clean = data_clean.fillna(0)
    
    return data_clean

def test_multiple_seeds(data, n_clusters=4, seed_range=range(1, 101)):
    """测试多个随机种子"""
    print(f"🔍 测试随机种子范围: {min(seed_range)}-{max(seed_range)}")
    print(f"🎯 聚类数量: {n_clusters}")
    
    results = []
    
    for i, seed in enumerate(seed_range):
        if (i + 1) % 20 == 0:
            print(f"  进度: {i+1}/{len(seed_range)} (种子: {seed})")
        
        try:
            # 创建KMeans模型
            model = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
            labels = model.fit_predict(data.values)
            
            # 计算评估指标
            silhouette = silhouette_score(data.values, labels)
            ch_score = calinski_harabasz_score(data.values, labels)
            db_score = davies_bouldin_score(data.values, labels)
            
            results.append({
                'seed': seed,
                'silhouette_score': silhouette,
                'calinski_harabasz_score': ch_score,
                'davies_bouldin_score': db_score,
                'inertia': model.inertia_,
                'n_iter': model.n_iter_,
                'labels': labels
            })
            
        except Exception as e:
            print(f"  ❌ 种子 {seed} 失败: {e}")
            results.append({
                'seed': seed,
                'silhouette_score': 0,
                'calinski_harabasz_score': 0,
                'davies_bouldin_score': float('inf'),
                'inertia': float('inf'),
                'n_iter': 0,
                'labels': None,
                'error': str(e)
            })
    
    return results

def analyze_seed_results(results):
    """分析随机种子结果"""
    print(f"\n📊 随机种子分析结果")
    print("=" * 60)
    
    # 过滤成功的结果
    successful_results = [r for r in results if r['silhouette_score'] > 0]
    
    if not successful_results:
        print("❌ 没有成功的聚类结果")
        return None
    
    # 提取指标
    seeds = [r['seed'] for r in successful_results]
    silhouette_scores = [r['silhouette_score'] for r in successful_results]
    ch_scores = [r['calinski_harabasz_score'] for r in successful_results]
    db_scores = [r['davies_bouldin_score'] for r in successful_results]
    
    # 统计分析
    print(f"📈 轮廓系数统计:")
    print(f"  平均值: {np.mean(silhouette_scores):.4f}")
    print(f"  标准差: {np.std(silhouette_scores):.4f}")
    print(f"  最大值: {np.max(silhouette_scores):.4f}")
    print(f"  最小值: {np.min(silhouette_scores):.4f}")
    
    print(f"\n📈 CH指数统计:")
    print(f"  平均值: {np.mean(ch_scores):.1f}")
    print(f"  标准差: {np.std(ch_scores):.1f}")
    print(f"  最大值: {np.max(ch_scores):.1f}")
    print(f"  最小值: {np.min(ch_scores):.1f}")
    
    print(f"\n📈 DB指数统计:")
    print(f"  平均值: {np.mean(db_scores):.4f}")
    print(f"  标准差: {np.std(db_scores):.4f}")
    print(f"  最大值: {np.max(db_scores):.4f}")
    print(f"  最小值: {np.min(db_scores):.4f}")
    
    # 找到最佳种子
    best_silhouette_idx = np.argmax(silhouette_scores)
    best_ch_idx = np.argmax(ch_scores)
    best_db_idx = np.argmin(db_scores)
    
    best_silhouette_seed = seeds[best_silhouette_idx]
    best_ch_seed = seeds[best_ch_idx]
    best_db_seed = seeds[best_db_idx]
    
    print(f"\n🏆 最佳种子推荐:")
    print(f"  轮廓系数最佳: 种子 {best_silhouette_seed} (分数: {silhouette_scores[best_silhouette_idx]:.4f})")
    print(f"  CH指数最佳: 种子 {best_ch_seed} (分数: {ch_scores[best_ch_idx]:.1f})")
    print(f"  DB指数最佳: 种子 {best_db_seed} (分数: {db_scores[best_db_idx]:.4f})")
    
    # 综合评分（轮廓系数权重最高）
    composite_scores = []
    for r in successful_results:
        # 标准化各指标到0-1范围
        silhouette_norm = (r['silhouette_score'] - np.min(silhouette_scores)) / (np.max(silhouette_scores) - np.min(silhouette_scores))
        ch_norm = (r['calinski_harabasz_score'] - np.min(ch_scores)) / (np.max(ch_scores) - np.min(ch_scores))
        db_norm = 1 - (r['davies_bouldin_score'] - np.min(db_scores)) / (np.max(db_scores) - np.min(db_scores))
        
        # 综合评分：轮廓系数权重0.5，CH权重0.3，DB权重0.2
        composite_score = 0.5 * silhouette_norm + 0.3 * ch_norm + 0.2 * db_norm
        composite_scores.append(composite_score)
    
    best_composite_idx = np.argmax(composite_scores)
    best_composite_seed = seeds[best_composite_idx]
    
    print(f"\n🎯 综合最佳种子: {best_composite_seed}")
    print(f"  综合评分: {composite_scores[best_composite_idx]:.4f}")
    print(f"  轮廓系数: {silhouette_scores[best_composite_idx]:.4f}")
    print(f"  CH指数: {ch_scores[best_composite_idx]:.1f}")
    print(f"  DB指数: {db_scores[best_composite_idx]:.4f}")
    
    return {
        'best_silhouette_seed': best_silhouette_seed,
        'best_ch_seed': best_ch_seed,
        'best_db_seed': best_db_seed,
        'best_composite_seed': best_composite_seed,
        'results': successful_results
    }

def plot_seed_analysis(results, save_path='seed_analysis.png'):
    """绘制随机种子分析图"""
    print(f"\n🎨 绘制随机种子分析图...")
    
    successful_results = [r for r in results if r['silhouette_score'] > 0]
    
    if not successful_results:
        print("❌ 无法绘制分析图，缺少成功结果")
        return
    
    seeds = [r['seed'] for r in successful_results]
    silhouette_scores = [r['silhouette_score'] for r in successful_results]
    ch_scores = [r['calinski_harabasz_score'] for r in successful_results]
    db_scores = [r['davies_bouldin_score'] for r in successful_results]
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 轮廓系数
    axes[0, 0].plot(seeds, silhouette_scores, 'bo-', alpha=0.7, markersize=4)
    axes[0, 0].set_title('轮廓系数 vs 随机种子')
    axes[0, 0].set_xlabel('随机种子')
    axes[0, 0].set_ylabel('轮廓系数')
    axes[0, 0].grid(True, alpha=0.3)
    
    # CH指数
    axes[0, 1].plot(seeds, ch_scores, 'ro-', alpha=0.7, markersize=4)
    axes[0, 1].set_title('CH指数 vs 随机种子')
    axes[0, 1].set_xlabel('随机种子')
    axes[0, 1].set_ylabel('CH指数')
    axes[0, 1].grid(True, alpha=0.3)
    
    # DB指数
    axes[1, 0].plot(seeds, db_scores, 'go-', alpha=0.7, markersize=4)
    axes[1, 0].set_title('DB指数 vs 随机种子')
    axes[1, 0].set_xlabel('随机种子')
    axes[1, 0].set_ylabel('DB指数')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 综合评分
    composite_scores = []
    for r in successful_results:
        silhouette_norm = (r['silhouette_score'] - np.min(silhouette_scores)) / (np.max(silhouette_scores) - np.min(silhouette_scores))
        ch_norm = (r['calinski_harabasz_score'] - np.min(ch_scores)) / (np.max(ch_scores) - np.min(ch_scores))
        db_norm = 1 - (r['davies_bouldin_score'] - np.min(db_scores)) / (np.max(db_scores) - np.min(db_scores))
        composite_score = 0.5 * silhouette_norm + 0.3 * ch_norm + 0.2 * db_norm
        composite_scores.append(composite_score)
    
    axes[1, 1].plot(seeds, composite_scores, 'mo-', alpha=0.7, markersize=4)
    axes[1, 1].set_title('综合评分 vs 随机种子')
    axes[1, 1].set_xlabel('随机种子')
    axes[1, 1].set_ylabel('综合评分')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 分析图已保存: {save_path}")
    plt.show()

def main():
    """主函数"""
    print("🍇 随机种子优化工具")
    print("=" * 50)
    
    # 加载数据
    data = load_data()
    if data is None:
        return
    
    # 准备数据
    data_clean = prepare_data(data)
    
    # 测试多个随机种子
    print(f"\n🔍 开始测试随机种子...")
    results = test_multiple_seeds(data_clean, n_clusters=4, seed_range=range(1, 101))
    
    # 分析结果
    analysis = analyze_seed_results(results)
    
    if analysis:
        # 绘制分析图
        plot_seed_analysis(results)
        
        print(f"\n🎉 随机种子优化完成！")
        print(f"  推荐使用种子: {analysis['best_composite_seed']}")
    else:
        print(f"\n❌ 随机种子优化失败")

if __name__ == "__main__":
    main()


