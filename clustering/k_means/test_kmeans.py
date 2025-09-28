#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
K-Means聚类算法测试脚本
测试BasicKMeans和ModernKMeans算法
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
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入sklearn KMeans算法
from sklearn.cluster import KMeans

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

def prepare_data(data):
    """准备聚类数据"""
    print("🔄 正在准备聚类数据...")
    
    # 处理缺失值
    data_clean = data.copy()
    
    # 定义渠道列名（这些应该是分类型数据，不是数值型）
    channel_cols = [
        '流动商贩/水果摊', '农贸市场/菜市场', '水果专卖店/小超市', '大型超市', 
        '水果批发市场', '葡萄园采摘', '淘宝/京东等综合电商平台', '拼多多等拼单电商平台', 
        '"每日优鲜"等生鲜电商平台', '小红书/今日头条等分享平台', '抖音/快手等直播短视频平台', 
        '微信朋友圈等社交平台', '社区/社群团购', '大型超市的线上下单外送平台'
    ]
    
    # 分离数值和分类特征
    # 首先获取所有数值型列
    all_numerical_cols = data_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # 从数值型列中排除渠道列（渠道数据虽然是0/1，但应该作为分类型处理）
    numerical_cols = [col for col in all_numerical_cols if col not in channel_cols]
    categorical_cols = data_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # 将渠道列添加到分类特征中
    categorical_cols.extend([col for col in channel_cols if col in data_clean.columns])
    
    print(f"  数值特征: {len(numerical_cols)} 个")
    print(f"  分类特征: {len(categorical_cols)} 个")
    print(f"  渠道特征: {len([col for col in channel_cols if col in data_clean.columns])} 个")
    
    # 处理数值特征
    if numerical_cols:
        imputer = SimpleImputer(strategy='mean')
        data_clean[numerical_cols] = imputer.fit_transform(data_clean[numerical_cols])
        scaler = StandardScaler()
        data_clean[numerical_cols] = scaler.fit_transform(data_clean[numerical_cols])
    
    # 定义有序分类变量（重要性评分等）
    ordinal_vars = [
        '年龄', '年食用量', '家庭人口数', '人均月收入', '价位',
        '果粒大小重要性', '果粒形状', '色泽重要性', '香型重要性', 
        '香气强度重要性', '肉质重要性', '酸甜度重要性', '有无籽重要性', 
        '果粉重要性', '剥皮容易程度重要性', '价格重要性', '新鲜度重要性', 
        '包装重要性', '品质重要性', '品种重要性', '销售环境重要性', 
        '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
    ]
    
    # 处理分类特征
    if categorical_cols:
        le = LabelEncoder()
        for col in categorical_cols:
            # 先处理缺失值
            if data_clean[col].isna().any():
                # 用众数填充缺失值
                mode_value = data_clean[col].mode()
                if len(mode_value) > 0:
                    data_clean[col] = data_clean[col].fillna(mode_value[0])
                else:
                    # 如果没有众数，用0填充
                    data_clean[col] = data_clean[col].fillna(0)
            
            # 对于渠道数据（0/1编码），直接保持原样，不需要LabelEncoder
            if col in channel_cols:
                # 确保是整数类型
                data_clean[col] = data_clean[col].astype(int)
                print(f"    渠道特征 {col}: 保持0/1编码")
            # 对于独热编码特征（包含_的特征），直接保持原样
            elif '_' in col:
                # 确保是整数类型
                data_clean[col] = data_clean[col].astype(int)
                print(f"    独热编码特征 {col}: 保持0/1编码")
            # 对于有序分类变量（重要性评分等），保持序数性质
            elif col in ordinal_vars:
                # 确保是整数类型，保持序数性质
                data_clean[col] = data_clean[col].astype(int)
                print(f"    有序分类特征 {col}: 保持序数编码")
            else:
                # 其他分类特征使用LabelEncoder
                data_clean[col] = le.fit_transform(data_clean[col].astype(str))
                print(f"    分类特征 {col}: 使用LabelEncoder编码")
    
    return data_clean, numerical_cols, categorical_cols


def test_sklearn_kmeans_1(data, optimal_k):
    """测试sklearn KMeans算法（种子42）"""
    print(f"\n🧪 测试sklearn KMeans (k={optimal_k}, 种子=42)")
    print("-" * 50)
    
    try:
        # 创建sklearn KMeans模型
        model = KMeans(
            n_clusters=optimal_k, 
            random_state=42, 
            n_init=20,      # 增加初始化次数，提高稳定性
            max_iter=200,   # 设置最大迭代次数
            tol=1e-4        # 设置收敛阈值
        )
        labels = model.fit_predict(data.values)
        
        # 计算评估指标 - 使用原始数据（未标准化的数据）
        # 获取未标准化的数据用于指标计算
        data_for_metrics = data.copy()
        
        # 对数值特征进行反标准化（如果有的话）
        # 注意：这里我们使用预处理后的数据，因为轮廓系数等指标通常基于预处理后的数据计算
        silhouette = silhouette_score(data.values, labels)
        ch_score = calinski_harabasz_score(data.values, labels)
        db_score = davies_bouldin_score(data.values, labels)
        
        metrics = {
            'silhouette_score': silhouette,
            'calinski_harabasz_score': ch_score,
            'davies_bouldin_score': db_score,
            'n_clusters': optimal_k,
            'inertia': model.inertia_,
            'n_iter': model.n_iter_
        }
        
        print(f"✅ 轮廓系数: {metrics['silhouette_score']:.4f}")
        print(f"✅ CH指数: {metrics['calinski_harabasz_score']:.1f}")
        print(f"✅ DB指数: {metrics['davies_bouldin_score']:.4f}")
        print(f"✅ 聚类数: {metrics['n_clusters']}")
        print(f"✅ 迭代次数: {metrics['n_iter']}")
        
        return {
            'success': True,
            'labels': labels,
            'metrics': metrics,
            'model': model
        }
        
    except Exception as e:
        print(f"❌ 失败: {e}")
        return {
            'success': False,
            'error': str(e),
            'labels': None,
            'metrics': None,
            'model': None
        }

def test_sklearn_kmeans_2(data, optimal_k):
    """测试sklearn KMeans算法（种子123）"""
    print(f"\n🧪 测试sklearn KMeans (k={optimal_k}, 种子=123)")
    print("-" * 50)
    
    try:
        # 创建sklearn KMeans模型
        model = KMeans(
            n_clusters=optimal_k, 
            random_state=123, 
            n_init=20,      # 增加初始化次数，提高稳定性
            max_iter=200,   # 设置最大迭代次数
            tol=1e-4        # 设置收敛阈值
        )
        labels = model.fit_predict(data.values)
        
        # 计算评估指标
        silhouette = silhouette_score(data.values, labels)
        ch_score = calinski_harabasz_score(data.values, labels)
        db_score = davies_bouldin_score(data.values, labels)
        
        metrics = {
            'silhouette_score': silhouette,
            'calinski_harabasz_score': ch_score,
            'davies_bouldin_score': db_score,
            'n_clusters': optimal_k,
            'inertia': model.inertia_,
            'n_iter': model.n_iter_
        }
        
        print(f"✅ 轮廓系数: {metrics['silhouette_score']:.4f}")
        print(f"✅ CH指数: {metrics['calinski_harabasz_score']:.1f}")
        print(f"✅ DB指数: {metrics['davies_bouldin_score']:.4f}")
        print(f"✅ 聚类数: {metrics['n_clusters']}")
        print(f"✅ 迭代次数: {metrics['n_iter']}")
        
        return {
            'success': True,
            'labels': labels,
            'metrics': metrics,
            'model': model
        }
        
    except Exception as e:
        print(f"❌ 失败: {e}")
        return {
            'success': False,
            'error': str(e),
            'labels': None,
            'metrics': None,
            'model': None
        }

def create_visualization(data, results, save_path='kmeans_results.png'):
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
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    algorithms = ['sklearn KMeans (种子42)', 'sklearn KMeans (种子123)']
    
    for i, (name, result) in enumerate(zip(algorithms, results)):
        if result['success'] and result['labels'] is not None:
            ax = axes[i]
            labels = result['labels']
            metrics = result['metrics']
            
            # 绘制聚类结果
            scatter = ax.scatter(data_2d[:, 0], data_2d[:, 1], c=labels, cmap='viridis', alpha=0.7)
            ax.set_title(f'{name}\n轮廓系数: {metrics["silhouette_score"]:.3f}\nCH: {metrics["calinski_harabasz_score"]:.1f}\nDB: {metrics["davies_bouldin_score"]:.3f}')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            plt.colorbar(scatter, ax=ax)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✅ 可视化已保存: {save_path}")
    plt.show()

def print_comparison(results):
    """打印算法比较结果"""
    print("\n" + "="*60)
    print("📊 K-Means算法比较结果")
    print("="*60)
    
    successful_results = [r for r in results if r['success']]
    
    if not successful_results:
        print("❌ 没有成功的聚类结果")
        return
    
    print(f"{'算法名称':<25} {'轮廓系数':<10} {'CH指数':<10} {'DB指数':<10} {'聚类数':<8}")
    print("-" * 70)
    
    for i, result in enumerate(results):
        if result['success']:
            metrics = result['metrics']
            algorithm_name = ['sklearn KMeans (种子42)', 'sklearn KMeans (种子123)'][i]
            print(f"{algorithm_name:<25} {metrics['silhouette_score']:<10.4f} {metrics['calinski_harabasz_score']:<10.1f} {metrics['davies_bouldin_score']:<10.4f} {metrics['n_clusters']:<8}")
    
    # 推荐最佳算法
    best_result = max(successful_results, key=lambda x: x['metrics']['silhouette_score'])
    
    # 找到最佳结果在原始结果列表中的索引
    best_index = 0
    for i, result in enumerate(results):
        if (result['success'] and 
            result['metrics']['silhouette_score'] == best_result['metrics']['silhouette_score']):
            best_index = i
            break
    
    best_name = ['sklearn KMeans (种子42)', 'sklearn KMeans (种子123)'][best_index]
    
    print(f"\n🏆 推荐算法: {best_name}")
    print(f"   轮廓系数: {best_result['metrics']['silhouette_score']:.4f}")
    print(f"   CH指数: {best_result['metrics']['calinski_harabasz_score']:.1f}")
    print(f"   DB指数: {best_result['metrics']['davies_bouldin_score']:.4f}")

def main():
    """主函数"""
    print("🍇 K-Means聚类算法测试")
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
    data_clean, numerical_cols, categorical_cols = prepare_data(data)
    
    # 使用指定的聚类数量
    optimal_k = 4
    print(f"🎯 使用指定聚类数量: {optimal_k}")
    
    # 测试两个算法
    results = []
    
    # 测试sklearn KMeans (种子42)
    sklearn_result_1 = test_sklearn_kmeans_1(data_clean, optimal_k)
    results.append(sklearn_result_1)
    
    # 测试sklearn KMeans (种子123)
    sklearn_result_2 = test_sklearn_kmeans_2(data_clean, optimal_k)
    results.append(sklearn_result_2)
    
    # 创建可视化
    create_visualization(data_clean, results)
    
    # 打印比较结果
    print_comparison(results)
    
    print(f"\n🎉 K-Means测试完成!")

if __name__ == "__main__":
    main()
