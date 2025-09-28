"""
聚类评估和可视化模块
提供全面的聚类质量评估和可视化功能
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score, homogeneity_score,
    completeness_score, v_measure_score
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class ClusteringEvaluator:
    """
    聚类评估器
    提供全面的聚类质量评估功能
    """
    
    def __init__(self):
        self.evaluation_results = {}
        self.comparison_results = {}
        
    def evaluate_clustering(self, X, labels, algorithm_name="Unknown"):
        """
        评估聚类质量
        
        Args:
            X: 输入数据
            labels: 聚类标签
            algorithm_name: 算法名称
            
        Returns:
            evaluation_results: 评估结果字典
        """
        print(f"评估 {algorithm_name} 聚类质量...")
        
        # 基本统计
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1) if -1 in labels else 0
        n_samples = len(labels)
        
        # 聚类大小分布
        cluster_sizes = [np.sum(labels == i) for i in range(n_clusters)]
        cluster_percentages = [size / n_samples * 100 for size in cluster_sizes]
        
        # 内部评估指标
        internal_metrics = {}
        if n_clusters > 1:
            # 只对非噪声点计算指标
            non_noise_mask = labels != -1
            if np.sum(non_noise_mask) > 1:
                try:
                    # 检查是否有足够的聚类来计算指标
                    unique_labels = np.unique(labels[non_noise_mask])
                    if len(unique_labels) >= 2:
                        internal_metrics = {
                            'silhouette_score': silhouette_score(X[non_noise_mask], labels[non_noise_mask]),
                            'calinski_harabasz_score': calinski_harabasz_score(X[non_noise_mask], labels[non_noise_mask]),
                            'davies_bouldin_score': davies_bouldin_score(X[non_noise_mask], labels[non_noise_mask])
                        }
                    else:
                        print(f"警告: 聚类数量不足，无法计算评估指标")
                        internal_metrics = {
                            'silhouette_score': 0.0,
                            'calinski_harabasz_score': 0.0,
                            'davies_bouldin_score': float('inf')
                        }
                except Exception as e:
                    print(f"计算评估指标时出错: {e}")
                    internal_metrics = {
                        'silhouette_score': 0.0,
                        'calinski_harabasz_score': 0.0,
                        'davies_bouldin_score': float('inf')
                    }
        
        # 聚类质量指标
        quality_metrics = {
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'noise_ratio': n_noise / n_samples if n_samples > 0 else 0,
            'avg_cluster_size': np.mean(cluster_sizes) if cluster_sizes else 0,
            'cluster_size_std': np.std(cluster_sizes) if cluster_sizes else 0,
            'cluster_balance': 1 - np.std(cluster_percentages) / np.mean(cluster_percentages) if cluster_percentages else 0
        }
        
        # 综合评估结果
        evaluation_results = {
            'algorithm': algorithm_name,
            'basic_stats': {
                'n_samples': n_samples,
                'n_clusters': n_clusters,
                'n_noise': n_noise
            },
            'cluster_distribution': {
                'sizes': cluster_sizes,
                'percentages': cluster_percentages
            },
            'internal_metrics': internal_metrics,
            'quality_metrics': quality_metrics
        }
        
        # 计算综合得分
        if internal_metrics:
            silhouette = internal_metrics.get('silhouette_score', 0)
            calinski = internal_metrics.get('calinski_harabasz_score', 0)
            davies = internal_metrics.get('davies_bouldin_score', 0)
            
            # 标准化得分
            silhouette_norm = max(0, silhouette)
            calinski_norm = min(1, calinski / 1000)  # 标准化到0-1
            davies_norm = max(0, 1 - davies)  # 越小越好，所以取反
            
            # 综合得分
            composite_score = (silhouette_norm + calinski_norm + davies_norm) / 3
            evaluation_results['composite_score'] = composite_score
        
        self.evaluation_results[algorithm_name] = evaluation_results
        
        print(f"评估完成 - 综合得分: {evaluation_results.get('composite_score', 0):.4f}")
        return evaluation_results
    
    def compare_algorithms(self, X, algorithm_results):
        """
        比较多个算法的性能
        
        Args:
            X: 输入数据
            algorithm_results: 算法结果字典 {algorithm_name: labels}
            
        Returns:
            comparison_results: 比较结果
        """
        print("比较多个算法的性能...")
        
        comparison_results = {}
        
        for algorithm_name, labels in algorithm_results.items():
            evaluation = self.evaluate_clustering(X, labels, algorithm_name)
            comparison_results[algorithm_name] = evaluation
        
        # 创建比较表
        comparison_df = pd.DataFrame({
            algorithm: {
                'n_clusters': results['basic_stats']['n_clusters'],
                'n_noise': results['basic_stats']['n_noise'],
                'silhouette_score': results['internal_metrics'].get('silhouette_score', 0),
                'calinski_harabasz_score': results['internal_metrics'].get('calinski_harabasz_score', 0),
                'davies_bouldin_score': results['internal_metrics'].get('davies_bouldin_score', 0),
                'composite_score': results.get('composite_score', 0)
            }
            for algorithm, results in comparison_results.items()
        }).T
        
        self.comparison_results = comparison_results
        return comparison_results, comparison_df
    
    def plot_evaluation_results(self, save_path=None):
        """绘制评估结果"""
        if not self.evaluation_results:
            print("没有评估结果可显示")
            return
        
        n_algorithms = len(self.evaluation_results)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        algorithms = list(self.evaluation_results.keys())
        
        # 子图1: 聚类数量比较
        axes[0, 0].bar(algorithms, [results['basic_stats']['n_clusters'] for results in self.evaluation_results.values()])
        axes[0, 0].set_title('聚类数量比较')
        axes[0, 0].set_ylabel('聚类数量')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 子图2: 噪声点比例
        axes[0, 1].bar(algorithms, [results['quality_metrics']['noise_ratio'] for results in self.evaluation_results.values()])
        axes[0, 1].set_title('噪声点比例')
        axes[0, 1].set_ylabel('噪声比例')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 子图3: 轮廓系数
        silhouette_scores = [results['internal_metrics'].get('silhouette_score', 0) for results in self.evaluation_results.values()]
        axes[0, 2].bar(algorithms, silhouette_scores)
        axes[0, 2].set_title('轮廓系数比较')
        axes[0, 2].set_ylabel('轮廓系数')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 子图4: Calinski-Harabasz指数
        calinski_scores = [results['internal_metrics'].get('calinski_harabasz_score', 0) for results in self.evaluation_results.values()]
        axes[1, 0].bar(algorithms, calinski_scores)
        axes[1, 0].set_title('Calinski-Harabasz指数比较')
        axes[1, 0].set_ylabel('CH指数')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 子图5: Davies-Bouldin指数
        davies_scores = [results['internal_metrics'].get('davies_bouldin_score', 0) for results in self.evaluation_results.values()]
        axes[1, 1].bar(algorithms, davies_scores)
        axes[1, 1].set_title('Davies-Bouldin指数比较')
        axes[1, 1].set_ylabel('DB指数')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 子图6: 综合得分
        composite_scores = [results.get('composite_score', 0) for results in self.evaluation_results.values()]
        axes[1, 2].bar(algorithms, composite_scores)
        axes[1, 2].set_title('综合得分比较')
        axes[1, 2].set_ylabel('综合得分')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_cluster_distribution(self, algorithm_name, save_path=None):
        """绘制聚类分布"""
        if algorithm_name not in self.evaluation_results:
            print(f"算法 {algorithm_name} 的评估结果不存在")
            return
        
        results = self.evaluation_results[algorithm_name]
        cluster_sizes = results['cluster_distribution']['sizes']
        cluster_percentages = results['cluster_distribution']['percentages']
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 子图1: 聚类大小分布
        axes[0].bar(range(len(cluster_sizes)), cluster_sizes)
        axes[0].set_title(f'{algorithm_name} - 聚类大小分布')
        axes[0].set_xlabel('聚类ID')
        axes[0].set_ylabel('样本数量')
        
        # 子图2: 聚类百分比分布
        axes[1].pie(cluster_percentages, labels=[f'聚类 {i}' for i in range(len(cluster_percentages))], 
                   autopct='%1.1f%%', startangle=90)
        axes[1].set_title(f'{algorithm_name} - 聚类百分比分布')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_evaluation_report(self, save_path=None):
        """生成评估报告"""
        if not self.evaluation_results:
            print("没有评估结果可生成报告")
            return
        
        report = []
        report.append("# 聚类算法评估报告\n")
        
        for algorithm_name, results in self.evaluation_results.items():
            report.append(f"## {algorithm_name}\n")
            
            # 基本统计
            basic_stats = results['basic_stats']
            report.append(f"### 基本统计:")
            report.append(f"- 样本数量: {basic_stats['n_samples']}")
            report.append(f"- 聚类数量: {basic_stats['n_clusters']}")
            report.append(f"- 噪声点数量: {basic_stats['n_noise']}\n")
            
            # 内部指标
            internal_metrics = results['internal_metrics']
            if internal_metrics:
                report.append(f"### 内部评估指标:")
                report.append(f"- 轮廓系数: {internal_metrics.get('silhouette_score', 0):.4f}")
                report.append(f"- Calinski-Harabasz指数: {internal_metrics.get('calinski_harabasz_score', 0):.4f}")
                report.append(f"- Davies-Bouldin指数: {internal_metrics.get('davies_bouldin_score', 0):.4f}\n")
            
            # 质量指标
            quality_metrics = results['quality_metrics']
            report.append(f"### 质量指标:")
            report.append(f"- 噪声比例: {quality_metrics['noise_ratio']:.4f}")
            report.append(f"- 平均聚类大小: {quality_metrics['avg_cluster_size']:.2f}")
            report.append(f"- 聚类平衡度: {quality_metrics['cluster_balance']:.4f}")
            
            if 'composite_score' in results:
                report.append(f"- 综合得分: {results['composite_score']:.4f}")
            
            report.append("\n---\n")
        
        # 算法比较
        if len(self.evaluation_results) > 1:
            report.append("## 算法比较\n")
            report.append("| 算法 | 聚类数量 | 噪声比例 | 轮廓系数 | 综合得分 |")
            report.append("|------|----------|----------|----------|----------|")
            
            for algorithm_name, results in self.evaluation_results.items():
                n_clusters = results['basic_stats']['n_clusters']
                noise_ratio = results['quality_metrics']['noise_ratio']
                silhouette = results['internal_metrics'].get('silhouette_score', 0)
                composite = results.get('composite_score', 0)
                
                report.append(f"| {algorithm_name} | {n_clusters} | {noise_ratio:.4f} | {silhouette:.4f} | {composite:.4f} |")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"评估报告已保存到: {save_path}")
        else:
            print(report_text)
        
        return report_text

class ClusteringVisualizer:
    """
    聚类可视化器
    提供丰富的聚类结果可视化功能
    """
    
    def __init__(self):
        self.visualization_data = {}
        
    def plot_clustering_results(self, X, labels, algorithm_name="Unknown", 
                              feature_names=None, save_path=None):
        """
        绘制聚类结果
        
        Args:
            X: 输入数据
            labels: 聚类标签
            algorithm_name: 算法名称
            feature_names: 特征名称
            save_path: 保存路径
        """
        print(f"绘制 {algorithm_name} 聚类结果...")
        
        # 使用PCA降维
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        
        # 使用t-SNE降维
        tsne = TSNE(n_components=2, random_state=42)
        X_tsne = tsne.fit_transform(X)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 子图1: PCA聚类结果
        unique_labels = set(labels)
        colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(unique_labels, colors):
            if k == -1:
                col = 'black'  # 噪声点
                marker = 'x'
                alpha = 0.6
            else:
                marker = 'o'
                alpha = 0.8
            
            class_member_mask = (labels == k)
            xy = X_pca[class_member_mask]
            axes[0, 0].scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker, 
                             alpha=alpha, s=30, label=f'聚类 {k}' if k != -1 else '噪声')
        
        axes[0, 0].set_title(f'{algorithm_name} - PCA聚类结果')
        axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 子图2: t-SNE聚类结果
        for k, col in zip(unique_labels, colors):
            if k == -1:
                col = 'black'
                marker = 'x'
                alpha = 0.6
            else:
                marker = 'o'
                alpha = 0.8
            
            class_member_mask = (labels == k)
            xy = X_tsne[class_member_mask]
            axes[0, 1].scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker, 
                             alpha=alpha, s=30, label=f'聚类 {k}' if k != -1 else '噪声')
        
        axes[0, 1].set_title(f'{algorithm_name} - t-SNE聚类结果')
        axes[0, 1].set_xlabel('t-SNE 1')
        axes[0, 1].set_ylabel('t-SNE 2')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 子图3: 聚类大小分布
        cluster_sizes = [np.sum(labels == i) for i in range(len(unique_labels) - (1 if -1 in labels else 0))]
        if -1 in labels:
            cluster_sizes.append(np.sum(labels == -1))
            labels_pie = [f'聚类 {i}' for i in range(len(cluster_sizes) - 1)] + ['噪声']
        else:
            labels_pie = [f'聚类 {i}' for i in range(len(cluster_sizes))]
        
        axes[1, 0].pie(cluster_sizes, labels=labels_pie, autopct='%1.1f%%', startangle=90)
        axes[1, 0].set_title('聚类大小分布')
        
        # 子图4: 特征重要性（如果有特征名称）
        if feature_names is not None:
            # 计算每个聚类的特征重要性
            feature_importance = {}
            for cluster_id in range(len(unique_labels) - (1 if -1 in labels else 0)):
                mask = labels == cluster_id
                if np.sum(mask) > 0:
                    cluster_data = X[mask]
                    cluster_center = np.mean(cluster_data, axis=0)
                    feature_importance[cluster_id] = cluster_center
            
            # 选择最重要的特征
            if feature_importance:
                all_features = list(feature_importance.values())
                feature_means = np.mean(all_features, axis=0)
                feature_std = np.std(all_features, axis=0)
                feature_importance_scores = np.abs(feature_means) / (feature_std + 1e-8)
                
                # 选择前10个最重要的特征
                top_features_idx = np.argsort(feature_importance_scores)[-10:]
                top_features_names = [feature_names[i] for i in top_features_idx]
                top_features_scores = feature_importance_scores[top_features_idx]
                
                axes[1, 1].barh(range(len(top_features_names)), top_features_scores)
                axes[1, 1].set_yticks(range(len(top_features_names)))
                axes[1, 1].set_yticklabels(top_features_names)
                axes[1, 1].set_title('特征重要性')
                axes[1, 1].set_xlabel('重要性得分')
            else:
                axes[1, 1].text(0.5, 0.5, '特征重要性\n不可用', 
                               ha='center', va='center', transform=axes[1, 1].transAxes)
                axes[1, 1].set_title('特征重要性')
        else:
            axes[1, 1].text(0.5, 0.5, '特征名称\n不可用', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('特征重要性')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return X_pca, X_tsne
    
    def plot_algorithm_comparison(self, X, algorithm_results, save_path=None):
        """
        绘制算法比较图
        
        Args:
            X: 输入数据
            algorithm_results: 算法结果字典 {algorithm_name: labels}
            save_path: 保存路径
        """
        print("绘制算法比较图...")
        
        n_algorithms = len(algorithm_results)
        fig, axes = plt.subplots(2, n_algorithms, figsize=(5 * n_algorithms, 10))
        
        if n_algorithms == 1:
            axes = axes.reshape(2, 1)
        
        # 使用PCA降维
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        
        for i, (algorithm_name, labels) in enumerate(algorithm_results.items()):
            # 子图1: PCA聚类结果
            unique_labels = set(labels)
            colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
            
            for k, col in zip(unique_labels, colors):
                if k == -1:
                    col = 'black'
                    marker = 'x'
                    alpha = 0.6
                else:
                    marker = 'o'
                    alpha = 0.8
                
                class_member_mask = (labels == k)
                xy = X_pca[class_member_mask]
                axes[0, i].scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker, 
                                 alpha=alpha, s=30, label=f'聚类 {k}' if k != -1 else '噪声')
            
            axes[0, i].set_title(f'{algorithm_name} - PCA聚类结果')
            axes[0, i].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            axes[0, i].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            axes[0, i].legend()
            axes[0, i].grid(True, alpha=0.3)
            
            # 子图2: 聚类大小分布
            cluster_sizes = [np.sum(labels == j) for j in range(len(unique_labels) - (1 if -1 in labels else 0))]
            if -1 in labels:
                cluster_sizes.append(np.sum(labels == -1))
                labels_pie = [f'聚类 {j}' for j in range(len(cluster_sizes) - 1)] + ['噪声']
            else:
                labels_pie = [f'聚类 {j}' for j in range(len(cluster_sizes))]
            
            axes[1, i].pie(cluster_sizes, labels=labels_pie, autopct='%1.1f%%', startangle=90)
            axes[1, i].set_title('聚类大小分布')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_interactive_3d(self, X, labels, algorithm_name="Unknown", save_path=None):
        """
        绘制交互式3D聚类结果
        
        Args:
            X: 输入数据
            labels: 聚类标签
            algorithm_name: 算法名称
            save_path: 保存路径
        """
        print(f"绘制 {algorithm_name} 交互式3D聚类结果...")
        
        # 使用PCA降维到3D
        pca = PCA(n_components=3)
        X_3d = pca.fit_transform(X)
        
        # 创建3D散点图
        fig = go.Figure(data=go.Scatter3d(
            x=X_3d[:, 0],
            y=X_3d[:, 1],
            z=X_3d[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color=labels,
                colorscale='Viridis',
                opacity=0.8
            ),
            text=[f'聚类 {label}' for label in labels],
            hovertemplate='<b>%{text}</b><br>' +
                         'PC1: %{x:.2f}<br>' +
                         'PC2: %{y:.2f}<br>' +
                         'PC3: %{z:.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=f'{algorithm_name} - 3D聚类结果',
            scene=dict(
                xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.2%})',
                yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.2%})',
                zaxis_title=f'PC3 ({pca.explained_variance_ratio_[2]:.2%})'
            ),
            width=800,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
            print(f"交互式3D图已保存到: {save_path}")
        
        fig.show()
        
        return fig

if __name__ == "__main__":
    # 测试聚类评估和可视化
    from data_preprocessing import DataPreprocessor
    from feature_selection import FeatureSelector
    
    # 加载和预处理数据
    preprocessor = DataPreprocessor()
    if preprocessor.load_data():
        X, processed_df = preprocessor.get_processed_data()
        
        if X is not None:
            # 特征选择
            selector = FeatureSelector()
            channel_df = preprocessor.get_channel_data()
            
            selected_features, results = selector.multi_target_feature_selection(
                X, channel_df, preprocessor.feature_names
            )
            
            X_selected, feature_names = selector.get_selected_features_data(X, preprocessor.feature_names)
            
            # 创建评估器和可视化器
            evaluator = ClusteringEvaluator()
            visualizer = ClusteringVisualizer()
            
            # 模拟一些聚类结果进行测试
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=3, random_state=42)
            labels = kmeans.fit_predict(X_selected)
            
            # 评估聚类质量
            evaluation_results = evaluator.evaluate_clustering(X_selected, labels, "K-means")
            
            # 可视化聚类结果
            visualizer.plot_clustering_results(X_selected, labels, "K-means", feature_names)
            
            # 生成评估报告
            evaluator.generate_evaluation_report()
