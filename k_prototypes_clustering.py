# -*- coding: utf-8 -*-
"""
葡萄消费者偏好聚类分析 - 使用K-Prototypes方法
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')

# 尝试导入kmodes，如果没有则使用替代方案
try:
    from kmodes.kprototypes import KPrototypes
    KPROTOTYPES_AVAILABLE = True
    print("K-Prototypes 可用")
except ImportError:
    KPROTOTYPES_AVAILABLE = False
    print("K-Prototypes 不可用，将使用替代方案")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_and_process_data():
    """加载和处理数据"""
    print("=== 加载数据 ===")
    df = pd.read_excel('select.xlsx')
    print(f"数据形状: {df.shape}")
    
    # 处理缺失值（-3代表缺失值）
    print("\n=== 处理缺失值 ===")
    processed_df = df.copy()
    
    # 定义变量类型
    categorical_features = [
        '性别', '年龄', '文化水平', '职业', '婚姻状况', '户口属性', '年食用量', 
        '常居地', '家庭人口数', '价位', '穗重', '紧密度', '香型', '香气强度', 
        '肉质', '葡萄口味', '有无籽', '果粉', '剥皮难易度'
    ]
    
    ordinal_features = [
        '果粒大小重要性', '果粒形状', '色泽重要性', '香型重要性', '香气强度重要性',
        '肉质重要性', '酸甜度重要性', '有无籽重要性', '果粉重要性', '剥皮容易程度重要性',
        '价格重要性', '新鲜度重要性', '包装重要性', '品质重要性', '品种重要性',
        '销售环境重要性', '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
    ]
    
    multi_choice_features = [
        '小果粒', '中果粒', '大果粒', '特大果粒',
        '球型或近球型', '椭球型', '长指型', '圆柱型',
        '黄白色', '绿色', '黄绿色', '粉红色', '红色', '紫红色', '紫黑色'
    ]
    
    income_features = ['人均月收入']
    
    # 处理缺失值
    for col in categorical_features:
        if col in processed_df.columns:
            mode_val = processed_df[col][processed_df[col] != -3].mode()
            if len(mode_val) > 0:
                processed_df[col] = processed_df[col].replace(-3, mode_val[0])
            else:
                processed_df[col] = processed_df[col].replace(-3, 0)
    
    for col in ordinal_features + income_features:
        if col in processed_df.columns:
            median_val = processed_df[col][processed_df[col] != -3].median()
            if not pd.isna(median_val):
                processed_df[col] = processed_df[col].replace(-3, int(median_val))
            else:
                processed_df[col] = processed_df[col].replace(-3, 0)
    
    for col in multi_choice_features:
        if col in processed_df.columns:
            processed_df[col] = processed_df[col].replace(-3, 0)
    
    print("缺失值处理完成!")
    return processed_df, categorical_features, ordinal_features, multi_choice_features, income_features

def advanced_feature_selection(df, n_features=20):
    """先进的特征筛选"""
    print(f"\n=== 特征筛选 (目标特征数: {n_features}) ===")
    
    # 选择数值特征
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    X_numeric = df[numeric_features]
    
    # 使用K-means创建伪标签进行特征筛选
    kmeans = KMeans(n_clusters=3, random_state=42)
    pseudo_labels = kmeans.fit_predict(X_numeric)
    
    # 1. 方差分析
    f_scores, p_values = f_classif(X_numeric, pseudo_labels)
    f_score_df = pd.DataFrame({
        'feature': numeric_features,
        'f_score': f_scores,
        'p_value': p_values
    }).sort_values('f_score', ascending=False)
    
    # 2. 互信息
    mi_scores = mutual_info_classif(X_numeric, pseudo_labels, random_state=42)
    mi_score_df = pd.DataFrame({
        'feature': numeric_features,
        'mi_score': mi_scores
    }).sort_values('mi_score', ascending=False)
    
    # 3. 随机森林
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_numeric, pseudo_labels)
    rf_importance_df = pd.DataFrame({
        'feature': numeric_features,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # 综合评分
    feature_scores = f_score_df.merge(mi_score_df, on='feature').merge(rf_importance_df, on='feature')
    
    # 标准化评分
    feature_scores['f_score_norm'] = (feature_scores['f_score'] - feature_scores['f_score'].min()) / (feature_scores['f_score'].max() - feature_scores['f_score'].min())
    feature_scores['mi_score_norm'] = (feature_scores['mi_score'] - feature_scores['mi_score'].min()) / (feature_scores['mi_score'].max() - feature_scores['mi_score'].min())
    feature_scores['importance_norm'] = (feature_scores['importance'] - feature_scores['importance'].min()) / (feature_scores['importance'].max() - feature_scores['importance'].min())
    
    # 综合评分
    feature_scores['composite_score'] = (
        feature_scores['f_score_norm'] * 0.4 + 
        feature_scores['mi_score_norm'] * 0.3 + 
        feature_scores['importance_norm'] * 0.3
    )
    
    feature_scores = feature_scores.sort_values('composite_score', ascending=False)
    
    print("综合评分前20个特征:")
    print(feature_scores.head(20)[['feature', 'composite_score']])
    
    selected_features = feature_scores.head(n_features)['feature'].tolist()
    print(f"\n选择的{len(selected_features)}个特征:")
    for i, feature in enumerate(selected_features, 1):
        print(f"{i:2d}. {feature}")
    
    return selected_features, feature_scores

def prepare_k_prototypes_data(df, selected_features, ordinal_features, income_features):
    """准备K-Prototypes数据"""
    print("\n=== 准备K-Prototypes数据 ===")
    
    # 选择特征
    clustering_data = df[selected_features].copy()
    
    # 分离数值特征和分类特征
    numerical_features = []
    categorical_features = []
    
    for feature in selected_features:
        if feature in ordinal_features or feature in income_features:
            numerical_features.append(feature)
        else:
            categorical_features.append(feature)
    
    print(f"数值特征 ({len(numerical_features)}个): {numerical_features}")
    print(f"分类特征 ({len(categorical_features)}个): {categorical_features}")
    
    # 标准化数值特征
    if numerical_features:
        scaler = StandardScaler()
        clustering_data[numerical_features] = scaler.fit_transform(clustering_data[numerical_features])
    
    # 对分类特征进行标签编码（K-Prototypes需要）
    if categorical_features:
        le_dict = {}
        for feature in categorical_features:
            le = LabelEncoder()
            clustering_data[feature] = le.fit_transform(clustering_data[feature].astype(str))
            le_dict[feature] = le
    
    # 确定分类特征的索引
    categorical_indices = [clustering_data.columns.get_loc(col) for col in categorical_features]
    
    return clustering_data, numerical_features, categorical_features, categorical_indices, le_dict

def k_prototypes_clustering(clustering_data, categorical_indices, n_clusters=5):
    """K-Prototypes聚类"""
    print(f"\n=== K-Prototypes聚类 (k={n_clusters}) ===")
    
    if KPROTOTYPES_AVAILABLE:
        try:
            # 使用K-Prototypes算法
            kp = KPrototypes(n_clusters=n_clusters, init='Huang', n_init=1, verbose=True, 
                           n_jobs=4, random_state=42)
            
            cluster_labels = kp.fit_predict(clustering_data, categorical=categorical_indices)
            
            # 计算聚类评估指标
            silhouette_avg = silhouette_score(clustering_data, cluster_labels)
            calinski_harabasz = calinski_harabasz_score(clustering_data, cluster_labels)
            
            print(f"轮廓系数: {silhouette_avg:.4f}")
            print(f"Calinski-Harabasz指数: {calinski_harabasz:.4f}")
            
            # 聚类结果统计
            cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
            print(f"\n各聚类样本数量:")
            for i, count in cluster_counts.items():
                print(f"聚类 {i}: {count} 个样本 ({count/len(cluster_labels)*100:.1f}%)")
            
            return cluster_labels, kp
            
        except Exception as e:
            print(f"K-Prototypes聚类失败: {e}")
            print("降级到K-Means聚类...")
            return fallback_kmeans_clustering(clustering_data, n_clusters)
    else:
        print("K-Prototypes不可用，使用K-Means聚类...")
        return fallback_kmeans_clustering(clustering_data, n_clusters)

def fallback_kmeans_clustering(clustering_data, n_clusters):
    """降级到K-Means聚类"""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(clustering_data)
    
    silhouette_avg = silhouette_score(clustering_data, cluster_labels)
    calinski_harabasz = calinski_harabasz_score(clustering_data, cluster_labels)
    
    print(f"轮廓系数: {silhouette_avg:.4f}")
    print(f"Calinski-Harabasz指数: {calinski_harabasz:.4f}")
    
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    print(f"\n各聚类样本数量:")
    for i, count in cluster_counts.items():
        print(f"聚类 {i}: {count} 个样本 ({count/len(cluster_labels)*100:.1f}%)")
    
    return cluster_labels, kmeans

def visualize_results(df, cluster_labels, selected_features, feature_scores, numerical_features, categorical_features):
    """可视化结果"""
    print("\n=== 生成可视化结果 ===")
    
    # 创建结果DataFrame
    results_df = df.copy()
    results_df['cluster'] = cluster_labels
    
    # 创建图形
    plt.figure(figsize=(20, 15))
    
    # 1. 聚类分布
    plt.subplot(3, 4, 1)
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    plt.pie(cluster_counts.values, labels=[f'聚类{i}' for i in cluster_counts.index], 
            autopct='%1.1f%%', startangle=90)
    plt.title('聚类分布')
    
    # 2. 特征重要性
    plt.subplot(3, 4, 2)
    top_features = feature_scores.head(10)
    plt.barh(range(len(top_features)), top_features['composite_score'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.title('特征重要性排名')
    plt.xlabel('综合评分')
    
    # 3-6. 主要特征在不同聚类中的分布
    for i, feature in enumerate(selected_features[:4]):
        plt.subplot(3, 4, 3+i)
        if feature in results_df.columns:
            if feature in numerical_features:
                # 数值特征用箱线图
                results_df.boxplot(column=feature, by='cluster', ax=plt.gca())
            else:
                # 分类特征用交叉表
                cross_tab = pd.crosstab(results_df['cluster'], results_df[feature])
                cross_tab.plot(kind='bar', ax=plt.gca())
            plt.title(f'{feature}分布')
            plt.suptitle('')
            if i < 3:
                plt.xticks(rotation=45)
    
    # 7. 聚类中心热力图
    plt.subplot(3, 4, 7)
    cluster_centers = results_df.groupby('cluster')[selected_features[:10]].mean()
    sns.heatmap(cluster_centers.T, annot=True, fmt='.2f', cmap='viridis')
    plt.title('聚类中心热力图(前10特征)')
    plt.xlabel('聚类')
    plt.ylabel('特征')
    
    # 8-11. 更多特征分析
    for i, feature in enumerate(selected_features[4:8]):
        plt.subplot(3, 4, 8+i)
        if feature in results_df.columns:
            if feature in numerical_features:
                results_df.boxplot(column=feature, by='cluster', ax=plt.gca())
            else:
                cross_tab = pd.crosstab(results_df['cluster'], results_df[feature])
                cross_tab.plot(kind='bar', ax=plt.gca())
            plt.title(f'{feature}分布')
            plt.suptitle('')
            plt.xticks(rotation=45)
    
    # 12. 聚类方法说明
    plt.subplot(3, 4, 12)
    plt.text(0.1, 0.8, f'聚类方法: {"K-Prototypes" if KPROTOTYPES_AVAILABLE else "K-Means"}', 
             fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.6, f'数值特征: {len(numerical_features)}个', 
             fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.4, f'分类特征: {len(categorical_features)}个', 
             fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.2, f'总特征数: {len(selected_features)}个', 
             fontsize=12, transform=plt.gca().transAxes)
    plt.title('聚类方法信息')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('k_prototypes_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results_df

def generate_report(results_df, selected_features, feature_scores, numerical_features, categorical_features):
    """生成分析报告"""
    print("\n=== 生成分析报告 ===")
    
    report = []
    report.append("葡萄消费者偏好聚类分析报告 (K-Prototypes方法)")
    report.append("=" * 60)
    report.append(f"数据样本数: {len(results_df)}")
    report.append(f"选择特征数: {len(selected_features)}")
    report.append(f"数值特征数: {len(numerical_features)}")
    report.append(f"分类特征数: {len(categorical_features)}")
    report.append(f"聚类数量: {results_df['cluster'].nunique()}")
    report.append(f"聚类方法: {'K-Prototypes' if KPROTOTYPES_AVAILABLE else 'K-Means'}")
    report.append("")
    
    report.append("选择的特征:")
    for i, feature in enumerate(selected_features, 1):
        feature_type = "数值" if feature in numerical_features else "分类"
        report.append(f"{i:2d}. {feature} ({feature_type})")
    report.append("")
    
    report.append("各聚类特征分析:")
    for cluster_id in sorted(results_df['cluster'].unique()):
        cluster_data = results_df[results_df['cluster'] == cluster_id]
        report.append(f"\n聚类 {cluster_id} (样本数: {len(cluster_data)})")
        
        # 分析主要特征
        for feature in selected_features[:10]:
            if feature in cluster_data.columns:
                if feature in numerical_features:
                    mean_val = cluster_data[feature].mean()
                    std_val = cluster_data[feature].std()
                    report.append(f"  {feature}: 平均值 {mean_val:.2f} ± {std_val:.2f}")
                else:
                    mode_val = cluster_data[feature].mode()
                    if len(mode_val) > 0:
                        report.append(f"  {feature}: 众数 {mode_val[0]}")
    
    # 保存报告
    with open('k_prototypes_report.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print("报告已保存到 k_prototypes_report.txt")
    print('\n'.join(report))
    
    return report

def main():
    """主函数"""
    print("开始葡萄消费者偏好聚类分析 (K-Prototypes方法)...")
    
    # 1. 加载和处理数据
    df, categorical_features, ordinal_features, multi_choice_features, income_features = load_and_process_data()
    
    # 2. 特征筛选
    selected_features, feature_scores = advanced_feature_selection(df, n_features=20)
    
    # 3. 准备K-Prototypes数据
    clustering_data, numerical_features, categorical_features, categorical_indices, le_dict = prepare_k_prototypes_data(
        df, selected_features, ordinal_features, income_features)
    
    # 4. K-Prototypes聚类
    cluster_labels, model = k_prototypes_clustering(clustering_data, categorical_indices, n_clusters=5)
    
    # 5. 可视化结果
    results_df = visualize_results(df, cluster_labels, selected_features, feature_scores, numerical_features, categorical_features)
    
    # 6. 生成报告
    generate_report(results_df, selected_features, feature_scores, numerical_features, categorical_features)
    
    print("\n分析完成！")
    return results_df

if __name__ == "__main__":
    results = main()
