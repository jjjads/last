#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gower距离层次聚类算法包
适用于混合数据类型（有序分类、无序分类、多选题等）
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class GowerHierarchicalClustering:
    """
    基于Gower距离的层次聚类算法
    适用于混合数据类型
    """
    
    def __init__(self, n_clusters=3, linkage_method='ward', random_state=42):
        """
        初始化Gower层次聚类
        
        Parameters:
        -----------
        n_clusters : int, default=3
            聚类数量
        linkage_method : str, default='ward'
            链接方法 ('ward', 'complete', 'average', 'single')
        random_state : int, default=42
            随机种子
        """
        self.n_clusters = n_clusters
        self.linkage_method = linkage_method
        self.random_state = random_state
        self.labels_ = None
        self.linkage_matrix_ = None
        self.distance_matrix_ = None
        
    def _calculate_gower_distance(self, X):
        """
        计算Gower距离矩阵
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        distance_matrix : array-like, shape (n_samples, n_samples)
            Gower距离矩阵
        """
        n_samples, n_features = X.shape
        distance_matrix = np.zeros((n_samples, n_samples))
        
        for i in range(n_samples):
            for j in range(n_samples):
                if i == j:
                    distance_matrix[i, j] = 0
                else:
                    # 计算每对样本之间的Gower距离
                    distances = []
                    
                    for k in range(n_features):
                        x_i = X[i, k]
                        x_j = X[j, k]
                        
                        # 处理缺失值
                        if pd.isna(x_i) or pd.isna(x_j):
                            distances.append(1)  # 缺失值距离为1
                        else:
                            # 对于有序分类数据（1-5评分），使用曼哈顿距离
                            if isinstance(x_i, (int, float)) and isinstance(x_j, (int, float)):
                                # 有序分类数据：计算标准化后的绝对差值
                                max_val = max(x_i, x_j)
                                min_val = min(x_i, x_j)
                                if max_val == min_val:
                                    distances.append(0)
                                else:
                                    distances.append(abs(x_i - x_j) / (max_val - min_val))
                            else:
                                # 分类型数据：相同为0，不同为1
                                distances.append(0 if x_i == x_j else 1)
                    
                    # Gower距离是所有特征距离的平均值
                    distance_matrix[i, j] = np.mean(distances)
        
        return distance_matrix
    
    def _calculate_gower_distance_optimized(self, X):
        """
        优化的Gower距离计算（向量化实现）
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        distance_matrix : array-like, shape (n_samples, n_samples)
            Gower距离矩阵
        """
        n_samples, n_features = X.shape
        distance_matrix = np.zeros((n_samples, n_samples))
        
        # 向量化计算
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                # 计算特征距离
                feature_distances = []
                
                for k in range(n_features):
                    x_i = X[i, k]
                    x_j = X[j, k]
                    
                    # 处理缺失值
                    if pd.isna(x_i) or pd.isna(x_j):
                        feature_distances.append(1)
                    else:
                        # 有序分类数据
                        if isinstance(x_i, (int, float)) and isinstance(x_j, (int, float)):
                            max_val = max(x_i, x_j)
                            min_val = min(x_i, x_j)
                            if max_val == min_val:
                                feature_distances.append(0)
                            else:
                                feature_distances.append(abs(x_i - x_j) / (max_val - min_val))
                        else:
                            # 分类型数据
                            feature_distances.append(0 if x_i == x_j else 1)
                
                # 计算Gower距离
                gower_dist = np.mean(feature_distances)
                distance_matrix[i, j] = gower_dist
                distance_matrix[j, i] = gower_dist  # 对称矩阵
        
        return distance_matrix
    
    def fit(self, X):
        """
        训练Gower层次聚类模型
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
        """
        print("🔄 计算Gower距离矩阵...")
        
        # 计算Gower距离矩阵
        self.distance_matrix_ = self._calculate_gower_distance_optimized(X)
        
        print("🔄 执行层次聚类...")
        
        # 将距离矩阵转换为压缩形式
        condensed_distances = pdist(self.distance_matrix_, metric='precomputed')
        
        # 执行层次聚类
        self.linkage_matrix_ = linkage(condensed_distances, method=self.linkage_method)
        
        # 获取聚类标签
        self.labels_ = fcluster(self.linkage_matrix_, self.n_clusters, criterion='maxclust')
        
        print(f"✅ Gower层次聚类完成，聚类数: {self.n_clusters}")
        
        return self
    
    def fit_predict(self, X):
        """
        训练模型并返回聚类标签
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        labels : array-like, shape (n_samples,)
            聚类标签
        """
        self.fit(X)
        return self.labels_
    
    def evaluate(self, X):
        """
        评估聚类结果
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        metrics : dict
            评估指标
        """
        if self.labels_ is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
        
        # 计算评估指标
        silhouette = silhouette_score(X, self.labels_)
        ch_score = calinski_harabasz_score(X, self.labels_)
        db_score = davies_bouldin_score(X, self.labels_)
        
        metrics = {
            'silhouette_score': silhouette,
            'calinski_harabasz_score': ch_score,
            'davies_bouldin_score': db_score,
            'n_clusters': self.n_clusters,
            'linkage_method': self.linkage_method
        }
        
        return metrics
    
    def plot_dendrogram(self, save_path='gower_dendrogram.png'):
        """
        绘制树状图
        
        Parameters:
        -----------
        save_path : str, default='gower_dendrogram.png'
            保存路径
        """
        if self.linkage_matrix_ is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 8))
        dendrogram(self.linkage_matrix_, truncate_mode='level', p=5)
        plt.title('Gower距离层次聚类树状图')
        plt.xlabel('样本索引')
        plt.ylabel('距离')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 树状图已保存: {save_path}")
        plt.show()

# 导出主要类
__all__ = ['GowerHierarchicalClustering']

