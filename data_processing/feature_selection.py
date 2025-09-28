"""
特征筛选模块
使用多种方法进行特征选择，包括相关性分析、方差分析、互信息等
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif, 
    VarianceThreshold, SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')

# 高级特征选择器将在类内部实现

class FeatureSelector:
    """特征选择器"""
    
    def __init__(self):
        self.selected_features = []
        self.feature_scores = {}
        self.correlation_matrix = None
        self.feature_importance = {}
        # 高级特征选择参数
        self.importance_threshold = 0.02
        self.max_features = 20
        self.random_state = 42
        # 特征选择策略：'threshold'（仅阈值）、'top_k'（前K个）、'adaptive'（自适应）
        self.selection_strategy = 'adaptive'
        
    def set_selection_strategy(self, strategy='adaptive', threshold=0.02, max_features=20):
        """
        设置特征选择策略
        
        Args:
            strategy: 选择策略 ('threshold', 'top_k', 'adaptive')
            threshold: 重要性阈值
            max_features: 最大特征数量
        """
        self.selection_strategy = strategy
        self.importance_threshold = threshold
        self.max_features = max_features
        print(f"特征选择策略已设置为: {strategy}")
        print(f"重要性阈值: {threshold}")
        print(f"最大特征数量: {max_features}")
        
    def variance_analysis(self, X, feature_names, threshold=0.01):
        """方差分析 - 移除低方差特征"""
        print("进行方差分析...")
        
        # 计算方差
        variances = np.var(X, axis=0)
        variance_df = pd.DataFrame({
            'feature': feature_names,
            'variance': variances
        }).sort_values('variance', ascending=False)
        
        # 选择方差大于阈值的特征
        high_variance_features = variance_df[variance_df['variance'] > threshold]
        print(f"移除低方差特征: {len(feature_names) - len(high_variance_features)}个")
        
        return high_variance_features['feature'].tolist(), variance_df
    
    def correlation_analysis(self, X, feature_names, threshold=0.95):
        """相关性分析 - 移除高相关特征"""
        print("进行相关性分析...")
        
        # 计算相关系数矩阵
        corr_matrix = np.corrcoef(X.T)
        self.correlation_matrix = corr_matrix
        
        # 找到高相关的特征对
        high_corr_pairs = []
        for i in range(len(feature_names)):
            for j in range(i+1, len(feature_names)):
                if abs(corr_matrix[i, j]) > threshold:
                    high_corr_pairs.append((feature_names[i], feature_names[j], corr_matrix[i, j]))
        
        # 移除高相关特征（保留方差较大的）
        features_to_remove = set()
        for feat1, feat2, corr in high_corr_pairs:
            var1 = np.var(X[:, feature_names.index(feat1)])
            var2 = np.var(X[:, feature_names.index(feat2)])
            if var1 >= var2:
                features_to_remove.add(feat2)
            else:
                features_to_remove.add(feat1)
        
        remaining_features = [f for f in feature_names if f not in features_to_remove]
        print(f"移除高相关特征: {len(features_to_remove)}个")
        
        return remaining_features, high_corr_pairs
    
    def mutual_information_analysis(self, X, y, feature_names, k=20):
        """互信息分析"""
        print("进行互信息分析...")
        
        # 计算互信息
        mi_scores = mutual_info_classif(X, y, random_state=42)
        
        # 创建特征重要性DataFrame
        mi_df = pd.DataFrame({
            'feature': feature_names,
            'mutual_info': mi_scores
        }).sort_values('mutual_info', ascending=False)
        
        # 选择前k个特征
        top_features = mi_df.head(k)['feature'].tolist()
        print(f"选择互信息前{k}个特征")
        
        return top_features, mi_df
    
    def random_forest_importance(self, X, y, feature_names, n_estimators=100):
        """随机森林特征重要性"""
        print("计算随机森林特征重要性...")
        
        # 训练随机森林
        rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        rf.fit(X, y)
        
        # 获取特征重要性
        importance_scores = rf.feature_importances_
        
        # 创建特征重要性DataFrame
        rf_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        self.feature_importance['random_forest'] = rf_df
        
        return rf_df
    
    def lasso_feature_selection(self, X, y, feature_names, cv=5):
        """Lasso特征选择"""
        print("进行Lasso特征选择...")
        
        # 使用LassoCV进行特征选择
        lasso = LassoCV(cv=cv, random_state=42, max_iter=1000)
        lasso.fit(X, y)
        
        # 获取非零系数特征
        non_zero_features = np.where(lasso.coef_ != 0)[0]
        selected_features = [feature_names[i] for i in non_zero_features]
        
        # 创建Lasso系数DataFrame
        lasso_df = pd.DataFrame({
            'feature': feature_names,
            'coefficient': lasso.coef_
        }).sort_values('coefficient', key=abs, ascending=False)
        
        print(f"Lasso选择了{len(selected_features)}个特征")
        
        return selected_features, lasso_df
    
    def hierarchical_clustering_features(self, X, feature_names, threshold=0.7):
        """基于层次聚类的特征选择"""
        print("进行层次聚类特征选择...")
        
        # 计算特征间距离
        distances = pdist(X.T, metric='correlation')
        linkage_matrix = linkage(distances, method='ward')
        
        # 根据聚类结果选择代表性特征
        from scipy.cluster.hierarchy import fcluster
        clusters = fcluster(linkage_matrix, t=threshold, criterion='distance')
        
        # 为每个聚类选择方差最大的特征
        selected_features = []
        for cluster_id in np.unique(clusters):
            cluster_indices = np.where(clusters == cluster_id)[0]
            cluster_features = [feature_names[i] for i in cluster_indices]
            
            # 计算每个特征的方差
            cluster_variances = [np.var(X[:, i]) for i in cluster_indices]
            best_feature_idx = cluster_indices[np.argmax(cluster_variances)]
            selected_features.append(feature_names[best_feature_idx])
        
        print(f"层次聚类选择了{len(selected_features)}个特征")
        
        return selected_features, clusters
    
    def multi_target_feature_selection(self, X, channel_data, feature_names, 
                                     variance_threshold=0.01,
                                     correlation_threshold=0.95,
                                     mi_k=20,
                                     rf_importance_threshold=0.01):
        """多目标特征选择 - 使用所有渠道信息"""
        print("开始多目标特征选择（使用所有渠道）...")
        
        # 1. 方差分析
        high_var_features, variance_df = self.variance_analysis(X, feature_names, variance_threshold)
        X_var = X[:, [feature_names.index(f) for f in high_var_features]]
        feature_names_var = high_var_features
        
        # 2. 相关性分析
        remaining_features, corr_pairs = self.correlation_analysis(X_var, feature_names_var, correlation_threshold)
        X_corr = X_var[:, [feature_names_var.index(f) for f in remaining_features]]
        feature_names_corr = remaining_features
        
        # 3. 为每个渠道计算特征重要性
        all_mi_features = []
        all_rf_features = []
        all_lasso_features = []
        
        print(f"分析{channel_data.shape[1]}个销售渠道...")
        
        for i, channel_name in enumerate(channel_data.columns):
            print(f"  处理渠道 {i+1}/{channel_data.shape[1]}: {channel_name}")
            y_channel = channel_data.iloc[:, i].values
            
            # 互信息分析
            mi_features, _ = self.mutual_information_analysis(X_corr, y_channel, feature_names_corr, mi_k)
            all_mi_features.extend(mi_features)
            
            # 随机森林重要性
            rf_df = self.random_forest_importance(X_corr, y_channel, feature_names_corr)
            top_rf_features = rf_df.head(len(feature_names_corr)//2)['feature'].tolist()
            all_rf_features.extend(top_rf_features)
            
            # Lasso特征选择
            lasso_features, _ = self.lasso_feature_selection(X_corr, y_channel, feature_names_corr)
            all_lasso_features.extend(lasso_features)
        
        # 4. 层次聚类特征选择
        hc_features, clusters = self.hierarchical_clustering_features(X_corr, feature_names_corr)
        
        # 5. 综合所有方法的结果
        feature_scores = {}
        for feature in feature_names_corr:
            score = 0
            # 计算该特征在所有渠道中的重要性
            mi_count = all_mi_features.count(feature)
            rf_count = all_rf_features.count(feature)
            lasso_count = all_lasso_features.count(feature)
            
            if feature in hc_features:
                score += 1
            
            # 根据在多个渠道中的重要性给分
            score += min(mi_count, 3)  # 最多3分
            score += min(rf_count, 3)  # 最多3分
            score += min(lasso_count, 3)  # 最多3分
            
            feature_scores[feature] = score
        
        # 选择得分最高的特征
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        final_features = [f for f, score in sorted_features if score >= 2]  # 至少得2分
        
        print(f"最终选择了{len(final_features)}个特征")
        print("特征得分分布:")
        for feature, score in sorted_features[:10]:  # 显示前10个特征
            print(f"  {feature}: {score}分")
        
        # 保存结果
        self.selected_features = final_features
        self.feature_scores = feature_scores
        
        return final_features, {
            'variance_analysis': variance_df,
            'correlation_pairs': corr_pairs,
            'feature_scores': feature_scores,
            'mi_features_count': {f: all_mi_features.count(f) for f in set(all_mi_features)},
            'rf_features_count': {f: all_rf_features.count(f) for f in set(all_rf_features)},
            'lasso_features_count': {f: all_lasso_features.count(f) for f in set(all_lasso_features)}
        }
    
    def comprehensive_feature_selection(self, X, y, feature_names, 
                                      variance_threshold=0.01,
                                      correlation_threshold=0.95,
                                      mi_k=20,
                                      rf_importance_threshold=0.01):
        """综合特征选择（单目标版本，保持向后兼容）"""
        print("开始综合特征选择...")
        
        # 1. 方差分析
        high_var_features, variance_df = self.variance_analysis(X, feature_names, variance_threshold)
        X_var = X[:, [feature_names.index(f) for f in high_var_features]]
        feature_names_var = high_var_features
        
        # 2. 相关性分析
        remaining_features, corr_pairs = self.correlation_analysis(X_var, feature_names_var, correlation_threshold)
        X_corr = X_var[:, [feature_names_var.index(f) for f in remaining_features]]
        feature_names_corr = remaining_features
        
        # 3. 互信息分析
        mi_features, mi_df = self.mutual_information_analysis(X_corr, y, feature_names_corr, mi_k)
        
        # 4. 随机森林重要性
        rf_df = self.random_forest_importance(X_corr, y, feature_names_corr)
        
        # 5. Lasso特征选择
        lasso_features, lasso_df = self.lasso_feature_selection(X_corr, y, feature_names_corr)
        
        # 6. 层次聚类特征选择
        hc_features, clusters = self.hierarchical_clustering_features(X_corr, feature_names_corr)
        
        # 综合所有方法的结果
        feature_scores = {}
        for feature in feature_names_corr:
            score = 0
            if feature in mi_features:
                score += 1
            if feature in lasso_features:
                score += 1
            if feature in hc_features:
                score += 1
            if feature in rf_df.head(len(feature_names_corr)//2)['feature'].tolist():
                score += 1
            feature_scores[feature] = score
        
        # 选择得分最高的特征
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        final_features = [f for f, score in sorted_features if score >= 2]  # 至少被2种方法选中
        
        print(f"最终选择了{len(final_features)}个特征")
        
        # 保存结果
        self.selected_features = final_features
        self.feature_scores = feature_scores
        
        return final_features, {
            'variance_analysis': variance_df,
            'correlation_pairs': corr_pairs,
            'mutual_information': mi_df,
            'random_forest': rf_df,
            'lasso_selection': lasso_df,
            'feature_scores': feature_scores
        }
    
    def plot_feature_importance(self, results, save_path=None):
        """绘制特征重要性图"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 方差分析
        variance_df = results['variance_analysis']
        axes[0, 0].barh(range(len(variance_df)), variance_df['variance'])
        axes[0, 0].set_yticks(range(len(variance_df)))
        axes[0, 0].set_yticklabels(variance_df['feature'], fontsize=8)
        axes[0, 0].set_title('特征方差分析')
        axes[0, 0].set_xlabel('方差')
        
        # 2. 互信息
        mi_df = results['mutual_information']
        axes[0, 1].barh(range(len(mi_df)), mi_df['mutual_info'])
        axes[0, 1].set_yticks(range(len(mi_df)))
        axes[0, 1].set_yticklabels(mi_df['feature'], fontsize=8)
        axes[0, 1].set_title('互信息分析')
        axes[0, 1].set_xlabel('互信息值')
        
        # 3. 随机森林重要性
        rf_df = results['random_forest']
        axes[1, 0].barh(range(len(rf_df)), rf_df['importance'])
        axes[1, 0].set_yticks(range(len(rf_df)))
        axes[1, 0].set_yticklabels(rf_df['feature'], fontsize=8)
        axes[1, 0].set_title('随机森林特征重要性')
        axes[1, 0].set_xlabel('重要性得分')
        
        # 4. 综合得分
        feature_scores = results['feature_scores']
        sorted_scores = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        features, scores = zip(*sorted_scores)
        axes[1, 1].barh(range(len(features)), scores)
        axes[1, 1].set_yticks(range(len(features)))
        axes[1, 1].set_yticklabels(features, fontsize=8)
        axes[1, 1].set_title('综合特征得分')
        axes[1, 1].set_xlabel('综合得分')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_selected_features_data(self, X, feature_names):
        """获取筛选后的特征数据"""
        if not self.selected_features:
            print("请先进行特征选择!")
            return None, None
        
        # 获取选中特征的索引
        selected_indices = [feature_names.index(f) for f in self.selected_features if f in feature_names]
        X_selected = X[:, selected_indices]
        
        return X_selected, self.selected_features
    
    def advanced_multi_target_feature_selection(self, X, channel_df, feature_names):
        """
        高级多目标特征选择
        基于嵌入法结合随机森林的特征选择方法
        适用于硕士论文级别的特征选择
        
        Args:
            X: 特征矩阵
            channel_df: 渠道数据框
            feature_names: 特征名称列表
            
        Returns:
            results: 特征选择结果
        """
        print("=== 高级多目标特征选择 ===")
        print("使用嵌入法结合随机森林进行特征选择")
        print(f"原始特征数量: {X.shape[1]}")
        print(f"渠道数量: {channel_df.shape[1]}")
        
        # 定义渠道分类
        channel_categories = {
            '传统线下渠道': [
                '流动商贩/水果摊', '农贸市场/菜市场', '水果专卖店/小超市', 
                '大型超市', '水果批发市场', '葡萄园采摘'
            ],
            '传统电商渠道': [
                '淘宝/京东等综合电商平台', '拼多多等拼单电商平台', 
                '"每日优鲜"等生鲜电商平台'
            ],
            '新兴电商渠道': [
                '小红书/今日头条等分享平台', '抖音/快手等直播短视频平台',
                '微信朋友圈等社交平台', '社区/社群团购', 
                '大型超市的线上下单外送平台'
            ]
        }
        
        # 定义特征组
        feature_groups = {
            '消费者个体属性': [
                '性别', '年龄', '文化水平', '职业', '婚姻状况', '家庭人口数',
                '人均月收入', '户口属性', '年食用量', '常居地'
            ],
            '鲜食葡萄属性': [
                '价位', '穗重', '紧密度', '果粒大小', '果粒形状', '果粒颜色',
                '香型', '香气强度', '肉质', '酸甜度', '有无籽', '果粉', '剥皮难易度'
            ],
            '购买行为偏好': [
                '果粒大小重要性', '果粒形状重要性', '色泽重要性', '香型重要性',
                '香气强度重要性', '肉质重要性', '酸甜度重要性', '有无籽重要性',
                '果粉重要性', '剥皮难易度重要性', '价格重要性', '新鲜度重要性',
                '包装重要性', '品质重要性', '品种重要性', '销售环境重要性',
                '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
            ]
        }
        
        # 为每个渠道计算特征重要性
        channel_importance = {}
        channel_scores = {}
        
        for i, channel in enumerate(channel_df.columns):
            print(f"处理渠道 {i+1}/{len(channel_df.columns)}: {channel}")
            
            # 获取该渠道的目标变量
            y_channel = channel_df.iloc[:, i]
            
            # 跳过全为0的渠道
            if y_channel.sum() == 0:
                continue
                
            # 使用随机森林计算特征重要性
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                random_state=self.random_state,
                n_jobs=-1
            )
            
            rf.fit(X, y_channel)
            importance = rf.feature_importances_
            
            # 存储重要性得分
            channel_importance[channel] = importance
            channel_scores[channel] = rf.score(X, y_channel)
            
        # 计算综合特征重要性
        all_importance = np.array(list(channel_importance.values()))
        combined_importance = np.mean(all_importance, axis=0)
        
        # 创建综合重要性DataFrame
        combined_df = pd.DataFrame({
            'feature': feature_names,
            'importance': combined_importance
        }).sort_values('importance', ascending=False)
        
        # 根据选择策略筛选特征
        if self.selection_strategy == 'threshold':
            # 仅使用阈值筛选
            important_features = combined_df[
                combined_df['importance'] > self.importance_threshold
            ]
            print(f"使用阈值策略：选择重要性 > {self.importance_threshold} 的所有特征")
            print(f"发现 {len(important_features)} 个重要特征")
            
        elif self.selection_strategy == 'top_k':
            # 选择前K个特征
            important_features = combined_df.head(self.max_features)
            print(f"使用前K个策略：选择重要性最高的前 {self.max_features} 个特征")
            print(f"最低重要性得分: {important_features['importance'].min():.4f}")
            
        elif self.selection_strategy == 'adaptive':
            # 自适应策略：优先选择超过阈值的特征，如果不够则补充
            threshold_features = combined_df[
                combined_df['importance'] > self.importance_threshold
            ]
            
            if len(threshold_features) >= self.max_features:
                # 如果超过阈值的特征足够多，选择其中重要性最高的
                important_features = threshold_features.head(self.max_features)
                print(f"自适应策略：从 {len(threshold_features)} 个超过阈值的特征中选择前 {self.max_features} 个")
            else:
                # 如果超过阈值的特征不够，选择所有超过阈值的特征
                important_features = threshold_features
                print(f"自适应策略：选择所有 {len(threshold_features)} 个超过阈值的特征")
                print(f"未达到最大限制 {self.max_features}，但已选择所有重要特征")
            
        else:
            raise ValueError(f"未知的选择策略: {self.selection_strategy}")
            
        selected_features = important_features['feature'].tolist()
        
        # 计算特征在不同渠道中的重要性
        feature_channel_importance = {}
        for feature in selected_features:
            feature_idx = feature_names.index(feature)
            channel_scores = {}
            for channel, importance in channel_importance.items():
                channel_scores[channel] = importance[feature_idx]
            feature_channel_importance[feature] = channel_scores
        
        results = {
            'selected_features': selected_features,
            'feature_importance': combined_df,
            'channel_importance': channel_importance,
            'feature_channel_importance': feature_channel_importance,
            'channel_scores': channel_scores,
            'importance_threshold': self.importance_threshold,
            'channel_categories': channel_categories,
            'feature_groups': feature_groups
        }
        
        # 更新当前选择器的状态
        self.selected_features = selected_features
        self.feature_importance = combined_df
        
        print(f"选中特征数量: {len(selected_features)}")
        print(f"重要性阈值: {self.importance_threshold}")
        
        return results
    
    def analyze_feature_groups(self, results):
        """
        分析特征组的重要性
        按照消费者个体属性、鲜食葡萄属性、购买行为偏好分类
        
        Args:
            results: 特征选择结果
            
        Returns:
            group_analysis: 特征组分析结果
        """
        print("\n=== 特征组重要性分析 ===")
        
        selected_features = results['selected_features']
        feature_importance = results['feature_importance']
        feature_groups = results['feature_groups']
        
        # 分析每个特征组的重要性
        group_importance = {}
        group_counts = {}
        
        for group_name, group_features in feature_groups.items():
            # 计算该组中选中特征的重要性
            group_selected = [f for f in selected_features if f in group_features]
            group_importance[group_name] = 0
            group_counts[group_name] = len(group_selected)
            
            for feature in group_selected:
                if feature in feature_importance['feature'].values:
                    importance = feature_importance[
                        feature_importance['feature'] == feature
                    ]['importance'].iloc[0]
                    group_importance[group_name] += importance
        
        # 创建特征组分析结果
        group_analysis = pd.DataFrame({
            '特征组': list(group_importance.keys()),
            '选中特征数量': list(group_counts.values()),
            '总特征数量': [len(features) for features in feature_groups.values()],
            '选中比例': [count/len(features) for count, features in 
                        zip(group_counts.values(), feature_groups.values())],
            '综合重要性': list(group_importance.values())
        }).sort_values('综合重要性', ascending=False)
        
        print("特征组分析结果:")
        print(group_analysis)
        
        return group_analysis
    
    def generate_advanced_report(self, results, save_path=None):
        """
        生成高级特征选择报告
        
        Args:
            results: 特征选择结果
            save_path: 保存路径
        """
        print("\n=== 生成特征选择报告 ===")
        
        report = []
        report.append("# 鲜食葡萄购买渠道选择影响因素分析报告")
        report.append("=" * 50)
        report.append("")
        
        # 基本信息
        report.append("## 1. 基本信息")
        report.append(f"- 原始特征数量: {len(results['feature_importance'])}")
        report.append(f"- 选中特征数量: {len(results['selected_features'])}")
        report.append(f"- 重要性阈值: {results['importance_threshold']}")
        report.append(f"- 渠道数量: {len(results['channel_importance'])}")
        report.append("")
        
        # 选中特征列表
        report.append("## 2. 选中的特征")
        for i, feature in enumerate(results['selected_features'], 1):
            importance = results['feature_importance'][
                results['feature_importance']['feature'] == feature
            ]['importance'].iloc[0]
            report.append(f"{i:2d}. {feature} (重要性: {importance:.4f})")
        report.append("")
        
        # 特征组分析
        report.append("## 3. 特征组分析")
        group_analysis = self.analyze_feature_groups(results)
        for _, row in group_analysis.iterrows():
            report.append(f"- {row['特征组']}: {row['选中特征数量']}/{row['总特征数量']} "
                        f"({row['选中比例']:.1%}), 重要性: {row['综合重要性']:.4f}")
        report.append("")
        
        # 渠道分析
        report.append("## 4. 渠道分析")
        for category, channels in results['channel_categories'].items():
            report.append(f"### {category}")
            for channel in channels:
                if channel in results['channel_scores']:
                    score = results['channel_scores'][channel]
                    report.append(f"- {channel}: 准确率 {score:.4f}")
        report.append("")
        
        # 保存报告
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"特征选择报告已保存到: {save_path}")
        
        print(report_text)
        return report_text
    
    def plot_advanced_importance(self, results, save_path=None):
        """
        绘制高级特征重要性图
        
        Args:
            results: 特征选择结果
            save_path: 保存路径
        """
        print("\n=== 绘制特征重要性图 ===")
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('鲜食葡萄购买渠道选择影响因素分析', fontsize=16, fontweight='bold')
        
        # 1. 综合特征重要性
        feature_importance = results['feature_importance']
        top_features = feature_importance.head(20)
        
        axes[0, 0].barh(range(len(top_features)), top_features['importance'], 
                       color='skyblue', alpha=0.8)
        axes[0, 0].set_yticks(range(len(top_features)))
        axes[0, 0].set_yticklabels(top_features['feature'], fontsize=10)
        axes[0, 0].set_title('综合特征重要性 (前20个)', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('重要性得分', fontsize=12)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 特征组重要性
        group_analysis = self.analyze_feature_groups(results)
        
        axes[0, 1].bar(range(len(group_analysis)), group_analysis['综合重要性'], 
                      color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
        axes[0, 1].set_xticks(range(len(group_analysis)))
        axes[0, 1].set_xticklabels(group_analysis['特征组'], fontsize=12)
        axes[0, 1].set_title('特征组重要性分析', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylabel('综合重要性', fontsize=12)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 渠道分类重要性
        channel_categories = results['channel_categories']
        category_importance = {}
        
        for category, channels in channel_categories.items():
            category_importance[category] = 0
            for channel in channels:
                if channel in results['channel_scores']:
                    category_importance[category] += results['channel_scores'][channel]
        
        axes[1, 0].pie(category_importance.values(), labels=category_importance.keys(), 
                      autopct='%1.1f%%', startangle=90, colors=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1, 0].set_title('渠道分类重要性分布', fontsize=14, fontweight='bold')
        
        # 4. 特征重要性分布
        axes[1, 1].hist(feature_importance['importance'], bins=20, 
                       color='lightgreen', alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(self.importance_threshold, color='red', linestyle='--', 
                          linewidth=2, label=f'阈值: {self.importance_threshold}')
        axes[1, 1].set_title('特征重要性分布', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('重要性得分', fontsize=12)
        axes[1, 1].set_ylabel('频数', fontsize=12)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征重要性图已保存到: {save_path}")
        
        plt.show()
        
        return fig

if __name__ == "__main__":
    # 测试特征选择
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    if preprocessor.load_data():
        X, processed_df = preprocessor.get_processed_data()
        if X is not None:
            # 获取所有渠道数据
            channel_df = preprocessor.get_channel_data()
            
            # 进行多目标特征选择（使用所有渠道）
            selector = FeatureSelector()
            selected_features, results = selector.multi_target_feature_selection(
                X, channel_df, preprocessor.feature_names
            )
            
            print(f"选择的特征: {selected_features}")
            
            # 获取筛选后的数据
            X_selected, feature_names = selector.get_selected_features_data(X, preprocessor.feature_names)
            print(f"筛选后数据形状: {X_selected.shape}")
            
            # 显示特征在不同渠道中的重要性
            print("\n特征在不同渠道中的重要性:")
            for feature in selected_features[:10]:  # 显示前10个特征
                mi_count = results['mi_features_count'].get(feature, 0)
                rf_count = results['rf_features_count'].get(feature, 0)
                lasso_count = results['lasso_features_count'].get(feature, 0)
                print(f"  {feature}: MI={mi_count}, RF={rf_count}, Lasso={lasso_count}")
