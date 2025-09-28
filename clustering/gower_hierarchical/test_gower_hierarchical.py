#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gower距离层次聚类测试脚本
适用于混合数据类型（有序分类、无序分类、多选题等）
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
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入Gower层次聚类
from __init__ import GowerHierarchicalClustering

# 导入特征选择模块
from data_processing.channel_feature_selection import ChannelFeatureSelector
from data_processing.data_preprocessing import DataPreprocessor

def load_data(use_channel_features=False):
    """加载数据"""
    print("🔄 正在加载数据...")
    
    try:
        # 加载数据
        selector = ChannelFeatureSelector()
        selector.load_data('../../select.xlsx', '../../channel.xlsx')
        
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
            preprocessor.load_data('../../select.xlsx', '../../channel.xlsx')
            X, processed_df = preprocessor.get_processed_data()
            return processed_df
        
        # 获取筛选后的数据
        print("  获取筛选后的数据...")
        X_selected, selected_feature_names = selector.get_selected_data()
        
        if X_selected is None:
            print("❌ 无法获取筛选后数据，使用原始数据")
            preprocessor = DataPreprocessor()
            preprocessor.load_data('../../select.xlsx', '../../channel.xlsx')
            X, processed_df = preprocessor.get_processed_data()
            return processed_df
        
        # 将筛选后的数据转换为DataFrame
        filtered_data = pd.DataFrame(X_selected, columns=selected_feature_names)
        print(f"  ✅ 筛选后数据加载完成，形状: {filtered_data.shape}")
        
        # 如果使用渠道特征，则添加渠道数据
        if use_channel_features:
            print("  添加渠道特征...")
            channel_data = pd.read_excel('../../channel.xlsx')
            print(f"  ✅ 渠道数据加载完成，形状: {channel_data.shape}")
            
            # 合并数据
            combined_data = pd.concat([filtered_data, channel_data], axis=1)
            print(f"  ✅ 组合数据完成，形状: {combined_data.shape}")
            print(f"    筛选特征数: {len(selected_feature_names)}")
            print(f"    渠道特征数: {len(channel_data.columns)}")
            print(f"    总特征数: {combined_data.shape[1]}")
            
            return combined_data
        else:
            return filtered_data
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None

def prepare_data_for_gower(data):
    """为Gower距离准备数据"""
    print("🔄 正在为Gower距离准备数据...")
    
    data_clean = data.copy()
    
    # 定义渠道列名
    channel_cols = [
        '流动商贩/水果摊', '农贸市场/菜市场', '水果专卖店/小超市', '大型超市', 
        '水果批发市场', '葡萄园采摘', '淘宝/京东等综合电商平台', '拼多多等拼单电商平台', 
        '"每日优鲜"等生鲜电商平台', '小红书/今日头条等分享平台', '抖音/快手等直播短视频平台', 
        '微信朋友圈等社交平台', '社区/社群团购', '大型超市的线上下单外送平台'
    ]
    
    # 定义有序分类变量
    ordinal_vars = [
        '年龄', '年食用量', '家庭人口数', '人均月收入', '价位',
        '果粒大小重要性', '果粒形状', '色泽重要性', '香型重要性', 
        '香气强度重要性', '肉质重要性', '酸甜度重要性', '有无籽重要性', 
        '果粉重要性', '剥皮容易程度重要性', '价格重要性', '新鲜度重要性', 
        '包装重要性', '品质重要性', '品种重要性', '销售环境重要性', 
        '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
    ]
    
    # 处理缺失值
    for col in data_clean.columns:
        if data_clean[col].isna().any():
            if col in channel_cols:
                # 渠道数据用0填充
                data_clean[col] = data_clean[col].fillna(0)
            elif col in ordinal_vars:
                # 有序分类变量用中位数填充
                data_clean[col] = data_clean[col].fillna(data_clean[col].median())
            else:
                # 其他变量用众数填充
                mode_value = data_clean[col].mode()
                if len(mode_value) > 0:
                    data_clean[col] = data_clean[col].fillna(mode_value[0])
                else:
                    data_clean[col] = data_clean[col].fillna(0)
    
    # 处理分类特征
    categorical_cols = data_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    categorical_cols.extend([col for col in channel_cols if col in data_clean.columns])
    
    if categorical_cols:
        le = LabelEncoder()
        for col in categorical_cols:
            if col in channel_cols:
                # 渠道数据保持0/1编码
                data_clean[col] = data_clean[col].astype(int)
                print(f"    渠道特征 {col}: 保持0/1编码")
            elif '_' in col:
                # 独热编码特征保持0/1编码
                data_clean[col] = data_clean[col].astype(int)
                print(f"    独热编码特征 {col}: 保持0/1编码")
            elif col in ordinal_vars:
                # 有序分类变量保持序数编码
                data_clean[col] = data_clean[col].astype(int)
                print(f"    有序分类特征 {col}: 保持序数编码")
            else:
                # 其他分类特征使用LabelEncoder
                data_clean[col] = le.fit_transform(data_clean[col].astype(str))
                print(f"    分类特征 {col}: 使用LabelEncoder编码")
    
    print(f"  ✅ 数据准备完成，形状: {data_clean.shape}")
    return data_clean

def test_gower_hierarchical(data, n_clusters=3, linkage_method='ward'):
    """测试Gower层次聚类"""
    print(f"\n🧪 测试Gower层次聚类 (k={n_clusters}, 链接方法={linkage_method})")
    print("-" * 60)
    
    try:
        # 创建Gower层次聚类模型
        model = GowerHierarchicalClustering(
            n_clusters=n_clusters,
            linkage_method=linkage_method,
            random_state=42
        )
        
        # 训练模型
        labels = model.fit_predict(data.values)
        
        # 评估聚类结果
        metrics = model.evaluate(data.values)
        
        print(f"✅ 轮廓系数: {metrics['silhouette_score']:.4f}")
        print(f"✅ CH指数: {metrics['calinski_harabasz_score']:.1f}")
        print(f"✅ DB指数: {metrics['davies_bouldin_score']:.4f}")
        print(f"✅ 聚类数: {metrics['n_clusters']}")
        print(f"✅ 链接方法: {metrics['linkage_method']}")
        
        # 绘制树状图
        model.plot_dendrogram(f'gower_dendrogram_{linkage_method}.png')
        
        return {
            'success': True,
            'labels': labels,
            'metrics': metrics,
            'model': model
        }
        
    except Exception as e:
        print(f"❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return {
            'success': False,
            'error': str(e),
            'labels': None,
            'metrics': None,
            'model': None
        }

def create_visualization(data, results, save_path='gower_hierarchical_results.png'):
    """创建可视化"""
    print("🎨 正在创建可视化...")
    
    # PCA降维
    try:
        pca = PCA(n_components=2, random_state=42)
        data_2d = pca.fit_transform(data.values)
    except:
        print("  ⚠️ PCA降维失败，使用前两个特征")
        data_2d = data.values[:, :2]
    
    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    linkage_methods = ['ward', 'complete', 'average', 'single']
    
    for i, (method, result) in enumerate(zip(linkage_methods, results)):
        if i < len(axes) and result['success'] and result['labels'] is not None:
            ax = axes[i]
            labels = result['labels']
            metrics = result['metrics']
            
            # 绘制聚类结果
            scatter = ax.scatter(data_2d[:, 0], data_2d[:, 1], c=labels, cmap='viridis', alpha=0.7)
            ax.set_title(f'Gower层次聚类 ({method})\n轮廓系数: {metrics["silhouette_score"]:.3f}\nCH: {metrics["calinski_harabasz_score"]:.1f}\nDB: {metrics["davies_bouldin_score"]:.3f}')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            plt.colorbar(scatter, ax=ax)
    
    # 隐藏多余的子图
    for i in range(len(results), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✅ 可视化已保存: {save_path}")
    plt.show()

def print_comparison(results):
    """打印算法比较结果"""
    print("\n" + "="*80)
    print("📊 Gower层次聚类算法比较结果")
    print("="*80)
    
    successful_results = [r for r in results if r['success']]
    
    if not successful_results:
        print("❌ 没有成功的聚类结果")
        return
    
    print(f"{'链接方法':<15} {'轮廓系数':<10} {'CH指数':<10} {'DB指数':<10} {'聚类数':<8}")
    print("-" * 70)
    
    linkage_methods = ['ward', 'complete', 'average', 'single']
    
    for i, result in enumerate(results):
        if result['success']:
            metrics = result['metrics']
            method_name = linkage_methods[i] if i < len(linkage_methods) else f"方法{i+1}"
            print(f"{method_name:<15} {metrics['silhouette_score']:<10.4f} {metrics['calinski_harabasz_score']:<10.1f} {metrics['davies_bouldin_score']:<10.4f} {metrics['n_clusters']:<8}")
    
    # 推荐最佳算法
    best_result = max(successful_results, key=lambda x: x['metrics']['silhouette_score'])
    
    # 找到最佳结果在原始结果列表中的索引
    best_index = 0
    for i, result in enumerate(results):
        if (result['success'] and 
            result['metrics']['silhouette_score'] == best_result['metrics']['silhouette_score']):
            best_index = i
            break
    
    best_name = linkage_methods[best_index] if best_index < len(linkage_methods) else f"方法{best_index+1}"
    
    print(f"\n🏆 推荐算法: {best_name}")
    print(f"   轮廓系数: {best_result['metrics']['silhouette_score']:.4f}")
    print(f"   CH指数: {best_result['metrics']['calinski_harabasz_score']:.1f}")
    print(f"   DB指数: {best_result['metrics']['davies_bouldin_score']:.4f}")

def main():
    """主函数"""
    print("🍇 Gower距离层次聚类算法测试")
    print("="*60)
    
    # 选择数据类型
    print("请选择数据类型:")
    print("1. 仅使用筛选后的特征数据")
    print("2. 使用筛选后的特征数据 + 渠道数据")
    
    try:
        choice = input("请输入选择 (1 或 2): ").strip()
        use_channel_features = (choice == "2")
        
        if use_channel_features:
            print("🎯 使用筛选特征 + 渠道数据")
        else:
            print("🎯 仅使用筛选特征数据")
            
    except KeyboardInterrupt:
        print("\n程序退出")
        return
    except:
        print("❌ 无效选择，默认使用筛选特征数据")
        use_channel_features = False
    
    # 加载数据
    data = load_data(use_channel_features=use_channel_features)
    if data is None:
        print("❌ 数据加载失败，程序退出")
        return
    
    # 准备数据
    data_clean = prepare_data_for_gower(data)
    
    # 使用指定的聚类数量
    optimal_k = 3
    print(f"🎯 使用指定聚类数量: {optimal_k}")
    
    # 测试不同的链接方法
    linkage_methods = ['ward', 'complete', 'average', 'single']
    results = []
    
    for method in linkage_methods:
        result = test_gower_hierarchical(data_clean, optimal_k, method)
        results.append(result)
    
    # 创建可视化
    create_visualization(data_clean, results)
    
    # 打印比较结果
    print_comparison(results)
    
    print(f"\n🎉 Gower层次聚类测试完成!")

if __name__ == "__main__":
    main()

