# -*- coding: utf-8 -*-
"""
模块化特征筛选器
可以独立使用，为不同聚类方法提供特征筛选功能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class FeatureSelector:
    def __init__(self, data_path='select.xlsx'):
        """初始化特征筛选器"""
        self.data_path = data_path
        self.df = None
        self.processed_df = None
        self.feature_scores = {}
        self.selected_features = None
        self.feature_names = None
        
    def load_and_process_data(self):
        """加载和处理数据"""
        print("=== 加载数据 ===")
        self.df = pd.read_excel(self.data_path)
        print(f"数据形状: {self.df.shape}")
        
        # 处理缺失值（-3代表缺失值）
        print("\n=== 处理缺失值 ===")
        self.processed_df = self.df.copy()
        
        # 定义变量类型
        categorical_features = [
            '性别', '年龄', '文化水平', '职业', '婚姻状况', '户口属性', '年食用量', 
            '常居地', '家庭人口数', '价位', '穗重', '紧密度', '香型', '香气强度', 
            '肉质', '葡萄口味', '有无籽', '果粉', '剥皮难易度'
        ]
        
        ordinal_features = [
            '果粒大小重要性', '果粒形状重要性', '色泽重要性', '香型重要性', '香气强度重要性',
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
            if col in self.processed_df.columns:
                mode_val = self.processed_df[col][self.processed_df[col] != -3].mode()
                if len(mode_val) > 0:
                    self.processed_df[col] = self.processed_df[col].replace(-3, mode_val[0])
                else:
                    self.processed_df[col] = self.processed_df[col].replace(-3, 0)
        
        for col in ordinal_features + income_features:
            if col in self.processed_df.columns:
                median_val = self.processed_df[col][self.processed_df[col] != -3].median()
                if not pd.isna(median_val):
                    self.processed_df[col] = self.processed_df[col].replace(-3, int(median_val))
                else:
                    self.processed_df[col] = self.processed_df[col].replace(-3, 0)
        
        for col in multi_choice_features:
            if col in self.processed_df.columns:
                self.processed_df[col] = self.processed_df[col].replace(-3, 0)
        
        print("缺失值处理完成!")
        return self.processed_df
    
    def create_pseudo_labels(self, n_clusters=3):
        """创建伪标签用于特征选择"""
        from sklearn.preprocessing import LabelEncoder
        
        # 获取所有特征
        all_features = self.processed_df.columns.tolist()
        X_processed = self.processed_df.copy()
        
        # 对分类特征进行编码
        label_encoders = {}
        for col in all_features:
            if X_processed[col].dtype == 'object':
                le = LabelEncoder()
                X_processed[col] = le.fit_transform(X_processed[col].astype(str))
                label_encoders[col] = le
        
        # 转换为数值类型
        X_numeric = X_processed.astype(float)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        pseudo_labels = kmeans.fit_predict(X_numeric)
        return X_numeric, pseudo_labels, all_features
    
    def method1_random_forest(self, X, y):
        """方法1: 随机森林特征重要性"""
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        return rf.feature_importances_
    
    def method2_lasso(self, X, y):
        """方法2: Lasso回归特征选择"""
        lasso = Lasso(alpha=0.01, random_state=42, max_iter=1000)
        lasso.fit(X, y)
        return np.abs(lasso.coef_)
    
    def method3_mutual_info(self, X, y):
        """方法3: 互信息特征选择"""
        return mutual_info_classif(X, y, random_state=42)
    
    def method4_f_test(self, X, y):
        """方法4: F-test特征选择"""
        f_selector = SelectKBest(score_func=f_classif, k='all')
        f_selector.fit(X, y)
        return f_selector.scores_
    
    def method5_elastic_net(self, X, y):
        """方法5: ElasticNet特征选择"""
        elastic = ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42, max_iter=1000)
        elastic.fit(X, y)
        return np.abs(elastic.coef_)
    
    def method6_rfecv(self, X, y):
        """方法6: RFECV (Recursive Feature Elimination with Cross-Validation)"""
        from sklearn.feature_selection import RFECV
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold
        
        # 创建基础估计器
        estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # 创建RFECV对象
        rfecv = RFECV(
            estimator=estimator,
            step=1,  # 每次移除1个特征
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring='accuracy',
            min_features_to_select=1
        )
        
        # 拟合RFECV
        rfecv.fit(X, y)
        
        # 获取特征排名 (排名越小越重要)
        rankings = rfecv.ranking_
        
        # 将排名转换为重要性分数 (排名越小，分数越高)
        max_rank = np.max(rankings)
        scores = (max_rank - rankings + 1) / max_rank
        
        return scores
    
    def normalize_scores(self, scores):
        """标准化评分到0-1范围"""
        if np.max(scores) > np.min(scores):
            return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))
        else:
            return np.zeros(len(scores))
    
    def fusion_selection(self, method1_name, method2_name, X, y, feature_names, n_features=20):
        """融合两种特征选择方法"""
        print(f"执行融合特征选择: {method1_name} + {method2_name}")
        
        # 获取方法字典
        methods = {
            'random_forest': self.method1_random_forest,
            'lasso': self.method2_lasso,
            'mutual_info': self.method3_mutual_info,
            'f_test': self.method4_f_test,
            'elastic_net': self.method5_elastic_net,
            'rfecv': self.method6_rfecv
        }
        
        # 执行两种方法
        scores1 = methods[method1_name](X, y)
        scores2 = methods[method2_name](X, y)
        
        # 标准化评分
        norm_scores1 = self.normalize_scores(scores1)
        norm_scores2 = self.normalize_scores(scores2)
        
        # 融合策略1: 加权平均 (60% + 40%)
        hybrid_scores_weighted = 0.6 * norm_scores1 + 0.4 * norm_scores2
        
        # 融合策略2: 乘积融合
        hybrid_scores_product = norm_scores1 * norm_scores2
        
        # 融合策略3: 最大值融合
        hybrid_scores_max = np.maximum(norm_scores1, norm_scores2)
        
        # 融合策略4: 调和平均
        hybrid_scores_harmonic = 2 * norm_scores1 * norm_scores2 / (norm_scores1 + norm_scores2 + 1e-8)
        
        # 融合策略5: 几何平均
        hybrid_scores_geometric = np.sqrt(norm_scores1 * norm_scores2 + 1e-8)
        
        # 为每种融合策略选择特征
        results = {}
        strategies = ['weighted', 'product', 'max', 'harmonic', 'geometric']
        strategy_scores = [hybrid_scores_weighted, hybrid_scores_product, hybrid_scores_max, 
                          hybrid_scores_harmonic, hybrid_scores_geometric]
        
        for strategy, scores in zip(strategies, strategy_scores):
            feature_ranking = np.argsort(scores)[::-1]
            selected_features = [feature_names[i] for i in feature_ranking[:n_features]]
            
            results[strategy] = {
                'selected_features': selected_features,
                'scores': scores,
                'top_score': np.max(scores)
            }
        
        return results, norm_scores1, norm_scores2
    
    def get_best_features(self, method1='random_forest', method2='lasso', n_features=20):
        """获取最佳特征选择结果"""
        print(f"获取最佳特征: {method1} + {method2}")
        
        # 加载数据
        if self.processed_df is None:
            self.load_and_process_data()
        
        # 创建伪标签
        X, y, feature_names = self.create_pseudo_labels()
        self.feature_names = feature_names
        
        # 执行融合选择
        results, scores1, scores2 = self.fusion_selection(method1, method2, X, y, feature_names, n_features)
        
        # 选择最佳策略
        best_strategy = max(results.keys(), key=lambda k: results[k]['top_score'])
        best_features = results[best_strategy]['selected_features']
        
        print(f"最佳融合策略: {best_strategy}")
        print(f"选择的特征数: {len(best_features)}")
        
        return best_features, results, best_strategy
    
    def get_selected_data(self, method1='random_forest', method2='lasso', n_features=20):
        """获取筛选后的数据"""
        print("获取筛选后的数据...")
        
        # 获取最佳特征
        best_features, results, best_strategy = self.get_best_features(method1, method2, n_features)
        
        # 获取筛选后的数据
        selected_data = self.processed_df[best_features].copy()
        
        print(f"筛选后数据形状: {selected_data.shape}")
        print(f"选择的特征: {best_features}")
        
        return selected_data, best_features, results, best_strategy
    
    def get_clustering_data(self, method1='random_forest', method2='lasso', n_features=20):
        """获取用于聚类的数据"""
        print("准备聚类数据...")
        
        # 获取筛选后的数据
        selected_data, best_features, results, best_strategy = self.get_selected_data(method1, method2, n_features)
        
        # 分离数值特征和分类特征
        numerical_features = []
        categorical_features = []
        
        ordinal_features = [
            '果粒大小重要性', '果粒形状重要性', '色泽重要性', '香型重要性', '香气强度重要性',
            '肉质重要性', '酸甜度重要性', '有无籽重要性', '果粉重要性', '剥皮容易程度重要性',
            '价格重要性', '新鲜度重要性', '包装重要性', '品质重要性', '品种重要性',
            '销售环境重要性', '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
        ]
        
        for feature in best_features:
            if feature in ordinal_features or feature == '人均月收入':
                numerical_features.append(feature)
            else:
                categorical_features.append(feature)
        
        print(f"数值特征: {numerical_features}")
        print(f"分类特征: {categorical_features}")
        
        # 标准化数值特征
        if numerical_features:
            scaler = StandardScaler()
            selected_data[numerical_features] = scaler.fit_transform(selected_data[numerical_features])
        
        # 对分类特征进行编码
        if categorical_features:
            le = LabelEncoder()
            for feature in categorical_features:
                selected_data[feature] = le.fit_transform(selected_data[feature].astype(str))
        
        return selected_data, numerical_features, categorical_features, best_features
    
    def save_results(self, method1='random_forest', method2='lasso', n_features=20):
        """保存特征选择结果"""
        print("保存特征选择结果...")
        
        # 获取结果
        selected_data, best_features, results, best_strategy = self.get_selected_data(method1, method2, n_features)
        
        # 保存筛选后的数据
        selected_data.to_csv(f'selected_features_{method1}_{method2}_{n_features}.csv', index=False)
        
        # 保存特征列表
        with open(f'selected_features_{method1}_{method2}_{n_features}.txt', 'w', encoding='utf-8') as f:
            f.write(f"特征选择方法: {method1} + {method2}\n")
            f.write(f"最佳融合策略: {best_strategy}\n")
            f.write(f"选择特征数: {len(best_features)}\n\n")
            f.write("选择的特征:\n")
            for i, feature in enumerate(best_features, 1):
                f.write(f"{i:2d}. {feature}\n")
        
        print(f"结果已保存到: selected_features_{method1}_{method2}_{n_features}.csv")
        print(f"特征列表已保存到: selected_features_{method1}_{method2}_{n_features}.txt")
        
        return selected_data, best_features
    
    def visualize_feature_importance(self, method1='random_forest', method2='lasso', n_features=20):
        """可视化特征重要程度"""
        print("=== 生成特征重要程度可视化 ===")
        
        # 获取特征选择结果
        best_features, results, best_strategy = self.get_best_features(method1, method2, n_features)
        
        # 创建伪标签
        X, y, feature_names = self.create_pseudo_labels()
        
        # 获取两种方法的原始评分
        methods = {
            'random_forest': self.method1_random_forest,
            'lasso': self.method2_lasso,
            'mutual_info': self.method3_mutual_info,
            'f_test': self.method4_f_test,
            'elastic_net': self.method5_elastic_net,
            'rfecv': self.method6_rfecv
        }
        
        scores1 = methods[method1](X, y)
        scores2 = methods[method2](X, y)
        
        # 标准化评分
        norm_scores1 = self.normalize_scores(scores1)
        norm_scores2 = self.normalize_scores(scores2)
        
        # 创建图形
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # 1. 两种方法对比
        top_indices = np.argsort(norm_scores1)[::-1][:n_features]
        x = np.arange(len(top_indices))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, norm_scores1[top_indices], width, label=method1, alpha=0.8)
        axes[0, 0].bar(x + width/2, norm_scores2[top_indices], width, label=method2, alpha=0.8)
        axes[0, 0].set_xlabel('特征排名')
        axes[0, 0].set_ylabel('重要性评分')
        axes[0, 0].set_title(f'{method1} vs {method2} 特征重要性对比')
        axes[0, 0].legend()
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels([feature_names[i] for i in top_indices], rotation=45)
        
        # 2. 融合策略对比
        strategies = ['weighted', 'product', 'max', 'harmonic', 'geometric']
        strategy_scores = []
        
        for strategy in strategies:
            if strategy in results:
                strategy_scores.append(results[strategy]['top_score'])
            else:
                strategy_scores.append(0)
        
        axes[0, 1].bar(range(len(strategies)), strategy_scores)
        axes[0, 1].set_xticks(range(len(strategies)))
        axes[0, 1].set_xticklabels(strategies, rotation=45)
        axes[0, 1].set_title('融合策略效果对比')
        axes[0, 1].set_ylabel('最高评分')
        
        # 3. 最佳融合策略特征分布
        if best_strategy in results:
            best_scores = results[best_strategy]['scores']
            top_indices = np.argsort(best_scores)[::-1][:n_features]
            
            axes[0, 2].barh(range(len(top_indices)), best_scores[top_indices])
            axes[0, 2].set_yticks(range(len(top_indices)))
            axes[0, 2].set_yticklabels([feature_names[i] for i in top_indices])
            axes[0, 2].set_title(f'最佳融合策略: {best_strategy}')
            axes[0, 2].set_xlabel('重要性评分')
        
        # 4. 方法相关性分析
        correlation = np.corrcoef(norm_scores1, norm_scores2)[0, 1]
        axes[1, 0].scatter(norm_scores1, norm_scores2, alpha=0.6)
        axes[1, 0].set_xlabel(f'{method1}评分')
        axes[1, 0].set_ylabel(f'{method2}评分')
        axes[1, 0].set_title(f'方法相关性: {correlation:.3f}')
        
        # 5. 特征重要性分布
        all_scores = norm_scores1 + norm_scores2
        axes[1, 1].hist(all_scores, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('重要性评分')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].set_title('特征重要性分布')
        
        # 6. 方法信息总结
        axes[1, 2].text(0.1, 0.8, '特征选择方法信息', fontsize=14, fontweight='bold', 
                       transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.7, f'方法1: {method1}', fontsize=12, transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.6, f'方法2: {method2}', fontsize=12, transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.5, f'最佳策略: {best_strategy}', fontsize=12, transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.4, f'选择特征数: {len(best_features)}', fontsize=12, transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.3, f'方法相关性: {correlation:.3f}', fontsize=12, transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.2, f'总特征数: {len(feature_names)}', fontsize=12, transform=axes[1, 2].transAxes)
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'feature_importance_{method1}_{method2}_{n_features}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return results, best_strategy
    
    def compare_methods_visualization(self, n_features=20):
        """比较不同方法组合的可视化"""
        print("=== 比较不同方法组合的可视化 ===")
        
        # 方法组合
        method_combinations = [
            ('random_forest', 'lasso'),
            ('mutual_info', 'f_test'),
            ('random_forest', 'mutual_info'),
            ('lasso', 'elastic_net'),
            ('f_test', 'elastic_net')
        ]
        
        # 创建图形
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        all_results = {}
        method_names = []
        best_scores = []
        
        for i, (method1, method2) in enumerate(method_combinations):
            print(f"\n--- 分析 {method1} + {method2} ---")
            
            try:
                # 获取结果
                best_features, results, best_strategy = self.get_best_features(method1, method2, n_features)
                
                # 记录结果
                all_results[f"{method1}_{method2}"] = {
                    'features': best_features,
                    'strategy': best_strategy,
                    'results': results
                }
                
                method_names.append(f"{method1}_{method2}")
                best_scores.append(results[best_strategy]['top_score'])
                
            except Exception as e:
                print(f"方法组合 {method1} + {method2} 失败: {e}")
                method_names.append(f"{method1}_{method2}")
                best_scores.append(0)
        
        # 1. 方法组合效果对比
        axes[0, 0].bar(range(len(method_names)), best_scores)
        axes[0, 0].set_xticks(range(len(method_names)))
        axes[0, 0].set_xticklabels(method_names, rotation=45)
        axes[0, 0].set_title('方法组合效果对比')
        axes[0, 0].set_ylabel('最高评分')
        
        # 2. 特征重叠分析
        if len(all_results) >= 2:
            # 比较前两种方法组合的特征重叠
            method1_features = set(all_results[list(all_results.keys())[0]]['features'])
            method2_features = set(all_results[list(all_results.keys())[1]]['features'])
            
            overlap = len(method1_features.intersection(method2_features))
            total = len(method1_features.union(method2_features))
            
            axes[0, 1].pie([overlap, total - overlap], labels=['重叠特征', '非重叠特征'], 
                          autopct='%1.1f%%', startangle=90)
            axes[0, 1].set_title('特征重叠分析')
        
        # 3. 方法稳定性分析
        stability_scores = []
        for method_name in method_names:
            if method_name in all_results:
                # 计算稳定性（基于特征选择的一致性）
                features = all_results[method_name]['features']
                stability = len(features) / n_features  # 简单稳定性指标
                stability_scores.append(stability)
            else:
                stability_scores.append(0)
        
        axes[0, 2].bar(range(len(method_names)), stability_scores)
        axes[0, 2].set_xticks(range(len(method_names)))
        axes[0, 2].set_xticklabels(method_names, rotation=45)
        axes[0, 2].set_title('方法稳定性分析')
        axes[0, 2].set_ylabel('稳定性评分')
        
        # 4. 最佳方法特征分布
        if all_results:
            best_method = max(all_results.keys(), key=lambda k: all_results[k]['results'][all_results[k]['strategy']]['top_score'])
            best_features = all_results[best_method]['features']
            
            # 显示前10个特征
            top_features = best_features[:10]
            axes[1, 0].barh(range(len(top_features)), range(len(top_features), 0, -1))
            axes[1, 0].set_yticks(range(len(top_features)))
            axes[1, 0].set_yticklabels(top_features)
            axes[1, 0].set_title(f'最佳方法: {best_method}')
            axes[1, 0].set_xlabel('特征排名')
        
        # 5. 方法组合总结
        axes[1, 1].text(0.1, 0.8, '方法组合总结', fontsize=14, fontweight='bold', 
                       transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.7, f'总方法组合数: {len(method_combinations)}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.6, f'成功方法数: {len(all_results)}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.5, f'最佳评分: {max(best_scores):.4f}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.4, f'平均评分: {np.mean(best_scores):.4f}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')
        
        # 6. 方法组合效果热力图
        if len(all_results) > 1:
            # 创建方法组合效果矩阵
            method_matrix = np.zeros((len(method_names), len(method_names)))
            for i, method1 in enumerate(method_names):
                for j, method2 in enumerate(method_names):
                    if i == j:
                        method_matrix[i, j] = best_scores[i]
                    else:
                        method_matrix[i, j] = (best_scores[i] + best_scores[j]) / 2
            
            sns.heatmap(method_matrix, annot=True, fmt='.3f', cmap='viridis', 
                       xticklabels=method_names, yticklabels=method_names, ax=axes[1, 2])
            axes[1, 2].set_title('方法组合效果热力图')
        
        plt.tight_layout()
        plt.savefig(f'method_comparison_{n_features}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return all_results
    
    def print_all_feature_importance(self, method1='random_forest', method2='lasso', n_features=20):
        """打印所有特征的重要程度"""
        print("=== 所有特征重要程度 ===")
        
        # 获取特征选择结果
        best_features, results, best_strategy = self.get_best_features(method1, method2, n_features)
        
        # 创建伪标签
        X, y, feature_names = self.create_pseudo_labels()
        
        # 获取两种方法的原始评分
        methods = {
            'random_forest': self.method1_random_forest,
            'lasso': self.method2_lasso,
            'mutual_info': self.method3_mutual_info,
            'f_test': self.method4_f_test,
            'elastic_net': self.method5_elastic_net,
            'rfecv': self.method6_rfecv
        }
        
        scores1 = methods[method1](X, y)
        scores2 = methods[method2](X, y)
        
        # 标准化评分
        norm_scores1 = self.normalize_scores(scores1)
        norm_scores2 = self.normalize_scores(scores2)
        
        # 获取最佳融合策略的评分
        best_scores = results[best_strategy]['scores']
        
        # 创建特征重要程度DataFrame
        feature_importance_df = pd.DataFrame({
            '特征名称': feature_names,
            f'{method1}_评分': norm_scores1,
            f'{method2}_评分': norm_scores2,
            '融合评分': best_scores,
            '是否被选择': [name in best_features for name in feature_names]
        })
        
        # 按融合评分排序
        feature_importance_df = feature_importance_df.sort_values('融合评分', ascending=False)
        
        print(f"\n方法组合: {method1} + {method2}")
        print(f"最佳融合策略: {best_strategy}")
        print(f"选择特征数: {n_features}")
        print(f"总特征数: {len(feature_names)}")
        print("=" * 80)
        
        # 打印所有特征的重要程度
        print(f"{'排名':<4} {'特征名称':<20} {f'{method1}_评分':<12} {f'{method2}_评分':<12} {'融合评分':<12} {'是否选择':<8}")
        print("-" * 80)
        
        for i, (_, row) in enumerate(feature_importance_df.iterrows(), 1):
            selected = "✓" if row['是否被选择'] else "✗"
            print(f"{i:<4} {row['特征名称']:<20} {row[f'{method1}_评分']:<12.4f} {row[f'{method2}_评分']:<12.4f} {row['融合评分']:<12.4f} {selected:<8}")
        
        # 打印统计信息
        print("\n" + "=" * 80)
        print("统计信息:")
        print(f"最高融合评分: {feature_importance_df['融合评分'].max():.4f}")
        print(f"最低融合评分: {feature_importance_df['融合评分'].min():.4f}")
        print(f"平均融合评分: {feature_importance_df['融合评分'].mean():.4f}")
        print(f"融合评分标准差: {feature_importance_df['融合评分'].std():.4f}")
        
        # 打印被选择的特征
        print(f"\n被选择的{len(best_features)}个特征:")
        for i, feature in enumerate(best_features, 1):
            feature_score = feature_importance_df[feature_importance_df['特征名称'] == feature]['融合评分'].iloc[0]
            print(f"{i:2d}. {feature} (评分: {feature_score:.4f})")
        
        # 生成特征重要程度图表
        self.plot_feature_importance_chart(feature_importance_df, method1, method2, n_features)
        
        return feature_importance_df
    
    def plot_feature_importance_chart(self, feature_importance_df, method1, method2, n_features):
        """生成特征重要程度图表"""
        print("=== 生成特征重要程度图表 ===")
        
        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        
        # 1. 所有特征重要程度排名
        all_features = feature_importance_df.sort_values('融合评分', ascending=True)
        
        axes[0, 0].barh(range(len(all_features)), all_features['融合评分'])
        axes[0, 0].set_yticks(range(len(all_features)))
        axes[0, 0].set_yticklabels(all_features['特征名称'], fontsize=6)
        axes[0, 0].set_xlabel('融合评分')
        axes[0, 0].set_title(f'所有特征重要程度排名 (共{len(all_features)}个特征)')
        axes[0, 0].invert_yaxis()
        
        # 2. 两种方法对比
        top_indices = feature_importance_df.head(20).index
        x = np.arange(len(top_indices))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, feature_importance_df.loc[top_indices, f'{method1}_评分'], 
                      width, label=method1, alpha=0.8)
        axes[0, 1].bar(x + width/2, feature_importance_df.loc[top_indices, f'{method2}_评分'], 
                      width, label=method2, alpha=0.8)
        axes[0, 1].set_xlabel('特征排名')
        axes[0, 1].set_ylabel('重要性评分')
        axes[0, 1].set_title(f'{method1} vs {method2} 对比')
        axes[0, 1].legend()
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(feature_importance_df.loc[top_indices, '特征名称'], rotation=45)
        
        # 3. 被选择的特征
        selected_features = feature_importance_df[feature_importance_df['是否被选择'] == True]
        
        axes[1, 0].barh(range(len(selected_features)), selected_features['融合评分'])
        axes[1, 0].set_yticks(range(len(selected_features)))
        axes[1, 0].set_yticklabels(selected_features['特征名称'])
        axes[1, 0].set_xlabel('融合评分')
        axes[1, 0].set_title(f'被选择的{len(selected_features)}个特征')
        axes[1, 0].invert_yaxis()
        
        # 4. 特征重要程度分布
        axes[1, 1].hist(feature_importance_df['融合评分'], bins=20, alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('融合评分')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].set_title('特征重要程度分布')
        
        # 添加统计信息
        stats_text = f"""
        统计信息:
        总特征数: {len(feature_importance_df)}
        选择特征数: {len(selected_features)}
        最高评分: {feature_importance_df['融合评分'].max():.4f}
        最低评分: {feature_importance_df['融合评分'].min():.4f}
        平均评分: {feature_importance_df['融合评分'].mean():.4f}
        标准差: {feature_importance_df['融合评分'].std():.4f}
        """
        
        # 在图上添加统计信息
        fig.text(0.02, 0.02, stats_text, fontsize=10, verticalalignment='bottom',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(f'feature_importance_{method1}_{method2}_{n_features}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"特征重要程度图表已保存到: feature_importance_{method1}_{method2}_{n_features}.png")
    
    def print_method_comparison(self, n_features=20):
        """打印不同方法组合的比较结果"""
        print("=== 不同方法组合比较 ===")
        
        # 方法组合
        method_combinations = [
            ('random_forest', 'lasso'),
            ('mutual_info', 'f_test'),
            ('random_forest', 'mutual_info'),
            ('lasso', 'elastic_net'),
            ('f_test', 'elastic_net')
        ]
        
        comparison_results = []
        
        for method1, method2 in method_combinations:
            print(f"\n--- 分析 {method1} + {method2} ---")
            
            try:
                # 获取结果
                best_features, results, best_strategy = self.get_best_features(method1, method2, n_features)
                
                # 记录结果
                comparison_results.append({
                    '方法组合': f"{method1}_{method2}",
                    '最佳策略': best_strategy,
                    '最高评分': results[best_strategy]['top_score'],
                    '选择特征数': len(best_features),
                    '前5个特征': best_features[:5]
                })
                
                print(f"最佳策略: {best_strategy}")
                print(f"最高评分: {results[best_strategy]['top_score']:.4f}")
                print(f"选择特征数: {len(best_features)}")
                print(f"前5个特征: {best_features[:5]}")
                
            except Exception as e:
                print(f"方法组合 {method1} + {method2} 失败: {e}")
                comparison_results.append({
                    '方法组合': f"{method1}_{method2}",
                    '最佳策略': '失败',
                    '最高评分': 0,
                    '选择特征数': 0,
                    '前5个特征': []
                })
        
        # 创建比较结果DataFrame
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df = comparison_df.sort_values('最高评分', ascending=False)
        
        print("\n" + "=" * 80)
        print("方法组合比较结果:")
        print(f"{'排名':<4} {'方法组合':<25} {'最佳策略':<15} {'最高评分':<12} {'特征数':<8} {'前5个特征':<50}")
        print("-" * 80)
        
        for i, (_, row) in enumerate(comparison_df.iterrows(), 1):
            top_features = ', '.join(row['前5个特征'][:3]) + ('...' if len(row['前5个特征']) > 3 else '')
            print(f"{i:<4} {row['方法组合']:<25} {row['最佳策略']:<15} {row['最高评分']:<12.4f} {row['选择特征数']:<8} {top_features:<50}")
        
        # 生成方法比较图表
        self.plot_method_comparison_chart(comparison_df, n_features)
        
        return comparison_df
    
    def plot_method_comparison_chart(self, comparison_df, n_features):
        """生成方法比较图表"""
        print("=== 生成方法比较图表 ===")
        
        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        
        # 1. 方法组合效果对比
        axes[0, 0].bar(range(len(comparison_df)), comparison_df['最高评分'])
        axes[0, 0].set_xticks(range(len(comparison_df)))
        axes[0, 0].set_xticklabels(comparison_df['方法组合'], rotation=45)
        axes[0, 0].set_ylabel('最高评分')
        axes[0, 0].set_title('方法组合效果对比')
        
        # 2. 最佳策略分布
        strategy_counts = comparison_df['最佳策略'].value_counts()
        axes[0, 1].pie(strategy_counts.values, labels=strategy_counts.index, autopct='%1.1f%%', startangle=90)
        axes[0, 1].set_title('最佳策略分布')
        
        # 3. 选择特征数对比
        axes[1, 0].bar(range(len(comparison_df)), comparison_df['选择特征数'])
        axes[1, 0].set_xticks(range(len(comparison_df)))
        axes[1, 0].set_xticklabels(comparison_df['方法组合'], rotation=45)
        axes[1, 0].set_ylabel('选择特征数')
        axes[1, 0].set_title('选择特征数对比')
        
        # 4. 方法组合总结
        axes[1, 1].text(0.1, 0.8, '方法组合总结', fontsize=14, fontweight='bold', 
                       transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.7, f'总方法组合数: {len(comparison_df)}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.6, f'成功方法数: {len(comparison_df[comparison_df["最高评分"] > 0])}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.5, f'最佳评分: {comparison_df["最高评分"].max():.4f}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.4, f'平均评分: {comparison_df["最高评分"].mean():.4f}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.3, f'目标特征数: {n_features}', 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'method_comparison_{n_features}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"方法比较图表已保存到: method_comparison_{n_features}.png")
    
    def plot_all_feature_importance(self, method1='random_forest', method2='lasso', n_features=20):
        """生成所有特征重要性的综合图表"""
        print("=== 生成所有特征重要性图表 ===")
        
        # 获取特征重要性数据
        feature_importance_df = self.print_all_feature_importance(method1, method2, n_features)
        
        # 创建大型综合图表
        fig = plt.figure(figsize=(24, 16))
        
        # 1. 所有特征重要程度排名 (大图)
        ax1 = plt.subplot(3, 3, (1, 3))
        all_features = feature_importance_df.sort_values('融合评分', ascending=True)
        colors = ['red' if x else 'lightblue' for x in all_features['是否被选择']]
        
        bars = ax1.barh(range(len(all_features)), all_features['融合评分'], color=colors)
        ax1.set_yticks(range(len(all_features)))
        ax1.set_yticklabels(all_features['特征名称'], fontsize=6)  # 减小字体以适应所有特征
        ax1.set_xlabel('融合评分', fontsize=12)
        ax1.set_title(f'所有特征重要程度排名 (共{len(all_features)}个特征, 红色=被选择, 蓝色=未选择)', fontsize=14, fontweight='bold')
        ax1.invert_yaxis()
        
        # 添加分界线
        if len(all_features) > n_features:
            ax1.axhline(y=len(all_features)-n_features-0.5, color='red', linestyle='--', alpha=0.7)
            ax1.text(ax1.get_xlim()[1]*0.7, len(all_features)-n_features, f'选择线 (前{n_features}个)', 
                    fontsize=10, color='red', fontweight='bold')
        
        # 2. 两种方法对比散点图
        ax2 = plt.subplot(3, 3, 4)
        ax2.scatter(feature_importance_df[f'{method1}_评分'], 
                   feature_importance_df[f'{method2}_评分'], 
                   c=feature_importance_df['是否被选择'], 
                   cmap='RdYlBu', alpha=0.7, s=50)
        ax2.set_xlabel(f'{method1}评分', fontsize=10)
        ax2.set_ylabel(f'{method2}评分', fontsize=10)
        ax2.set_title(f'{method1} vs {method2} 散点图', fontsize=12)
        
        # 添加对角线
        min_val = min(feature_importance_df[f'{method1}_评分'].min(), 
                     feature_importance_df[f'{method2}_评分'].min())
        max_val = max(feature_importance_df[f'{method1}_评分'].max(), 
                     feature_importance_df[f'{method2}_评分'].max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
        
        # 3. 特征重要程度分布直方图
        ax3 = plt.subplot(3, 3, 5)
        ax3.hist(feature_importance_df['融合评分'], bins=20, alpha=0.7, 
                color='skyblue', edgecolor='black')
        ax3.axvline(feature_importance_df['融合评分'].quantile(0.8), 
                   color='red', linestyle='--', label=f'前20%分位线')
        ax3.set_xlabel('融合评分', fontsize=10)
        ax3.set_ylabel('频次', fontsize=10)
        ax3.set_title('特征重要程度分布', fontsize=12)
        ax3.legend()
        
        # 4. 被选择特征的详细排名
        ax4 = plt.subplot(3, 3, 6)
        selected_features = feature_importance_df[feature_importance_df['是否被选择'] == True]
        if len(selected_features) > 0:
            ax4.barh(range(len(selected_features)), selected_features['融合评分'], 
                    color='red', alpha=0.7)
            ax4.set_yticks(range(len(selected_features)))
            ax4.set_yticklabels(selected_features['特征名称'], fontsize=8)
            ax4.set_xlabel('融合评分', fontsize=10)
            ax4.set_title(f'被选择的{len(selected_features)}个特征', fontsize=12)
            ax4.invert_yaxis()
        
        # 5. 方法相关性热力图
        ax5 = plt.subplot(3, 3, 7)
        correlation_data = feature_importance_df[[f'{method1}_评分', f'{method2}_评分', '融合评分']].corr()
        im = ax5.imshow(correlation_data, cmap='coolwarm', vmin=-1, vmax=1)
        ax5.set_xticks(range(len(correlation_data.columns)))
        ax5.set_yticks(range(len(correlation_data.index)))
        ax5.set_xticklabels(correlation_data.columns, fontsize=8)
        ax5.set_yticklabels(correlation_data.index, fontsize=8)
        ax5.set_title('方法相关性热力图', fontsize=12)
        
        # 添加数值标注
        for i in range(len(correlation_data)):
            for j in range(len(correlation_data.columns)):
                text = ax5.text(j, i, f'{correlation_data.iloc[i, j]:.3f}',
                               ha="center", va="center", color="black", fontsize=8)
        
        # 6. 特征类型分布
        ax6 = plt.subplot(3, 3, 8)
        feature_types = []
        
        # 定义特征类型
        nominal_features = [
            '性别', '年龄', '文化水平', '职业', '婚姻状况', '户口属性', '年食用量', 
            '常居地', '家庭人口数', '价位', '穗重', '紧密度', '香型', '香气强度', 
            '肉质', '葡萄口味', '有无籽', '果粉', '剥皮难易度'
        ]
        
        ordinal_features = [
            '果粒大小重要性', '果粒形状重要性', '色泽重要性', '香型重要性', 
            '香气强度重要性', '肉质重要性', '酸甜度重要性', '有无籽重要性', 
            '果粉重要性', '剥皮容易程度重要性', '价格重要性', '新鲜度重要性', 
            '包装重要性', '品质重要性', '品种重要性', '销售环境重要性', 
            '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
        ]
        
        multi_choice_features = [
            '小果粒', '中果粒', '大果粒', '特大果粒', '球型或近球型', '椭球型', 
            '长指型', '圆柱型', '黄白色', '绿色', '黄绿色', '粉红色', '红色', 
            '紫红色', '紫黑色'
        ]
        
        for feature in feature_importance_df['特征名称']:
            if feature in nominal_features:
                feature_types.append('无序分类')
            elif feature in ordinal_features:
                feature_types.append('有序分类')
            elif feature in multi_choice_features:
                feature_types.append('多选')
            else:
                feature_types.append('其他')
        
        type_counts = pd.Series(feature_types).value_counts()
        ax6.pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%', 
               startangle=90, colors=['lightcoral', 'lightblue', 'lightgreen', 'lightyellow'])
        ax6.set_title('特征类型分布', fontsize=12)
        
        # 7. 统计信息文本
        ax7 = plt.subplot(3, 3, 9)
        ax7.axis('off')
        
        # 计算统计信息
        total_features = len(feature_importance_df)
        selected_count = len(feature_importance_df[feature_importance_df['是否被选择'] == True])
        max_score = feature_importance_df['融合评分'].max()
        min_score = feature_importance_df['融合评分'].min()
        mean_score = feature_importance_df['融合评分'].mean()
        std_score = feature_importance_df['融合评分'].std()
        
        # 方法相关性
        method_corr = feature_importance_df[f'{method1}_评分'].corr(feature_importance_df[f'{method2}_评分'])
        
        stats_text = f"""
        特征选择统计信息
        
        总特征数: {total_features}
        选择特征数: {selected_count}
        选择比例: {selected_count/total_features*100:.1f}%
        
        融合评分统计:
        最高评分: {max_score:.4f}
        最低评分: {min_score:.4f}
        平均评分: {mean_score:.4f}
        标准差: {std_score:.4f}
        
        方法相关性:
        {method1} vs {method2}: {method_corr:.4f}
        
        目标特征数: {n_features}
        实际选择: {selected_count}
        """
        
        ax7.text(0.05, 0.95, stats_text, transform=ax7.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", 
                facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(f'all_feature_importance_{method1}_{method2}_{n_features}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"所有特征重要性图表已保存到: all_feature_importance_{method1}_{method2}_{n_features}.png")
        
        return feature_importance_df

# 使用示例
if __name__ == "__main__":
    # 创建特征选择器
    selector = FeatureSelector('select.xlsx')
    
    # 方法1: 获取最佳特征
    best_features = selector.get_best_features('random_forest', 'lasso', n_features=20)
    
    # 方法2: 获取筛选后的数据
    selected_data = selector.get_selected_data('random_forest', 'lasso', n_features=20)
    
    # 方法3: 获取聚类数据
    clustering_data = selector.get_clustering_data('random_forest', 'lasso', n_features=20)
    
    # 方法4: 保存结果
    selector.save_results('random_forest', 'lasso', n_features=20)
    
    # 方法5: 可视化特征重要程度
    selector.visualize_feature_importance('random_forest', 'lasso', n_features=20)
    
    # 方法6: 比较不同方法组合
    selector.compare_methods_visualization(n_features=20)
