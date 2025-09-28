#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级特征筛选模块 - 硕士论文级别
基于嵌入法结合随机森林的特征选择方法
针对鲜食葡萄购买渠道选择的影响因素分析
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, RFE, SelectKBest, mutual_info_classif
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class AdvancedFeatureSelector:
    """
    高级特征选择器
    基于嵌入法结合随机森林的特征选择方法
    适用于鲜食葡萄购买渠道选择的影响因素分析
    """
    
    def __init__(self, importance_threshold=0.02, max_features=20, random_state=42):
        """
        初始化高级特征选择器
        
        Args:
            importance_threshold: 特征重要性阈值，默认0.02
            max_features: 最大特征数量，默认20
            random_state: 随机种子
        """
        self.importance_threshold = importance_threshold
        self.max_features = max_features
        self.random_state = random_state
        self.selected_features = None
        self.feature_importance = None
        self.feature_groups = None
        self.channel_categories = None
        
    def _define_channel_categories(self):
        """
        定义14种购买渠道分类
        根据论文中的分类标准
        """
        self.channel_categories = {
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
        
    def _define_feature_groups(self):
        """
        定义40个影响因素的分类
        根据论文中的分类标准
        """
        self.feature_groups = {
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
        
    def embedded_feature_selection(self, X, y, feature_names):
        """
        嵌入法特征选择
        结合随机森林模型进行特征选择
        
        Args:
            X: 特征矩阵
            y: 目标变量
            feature_names: 特征名称列表
            
        Returns:
            selected_features: 选中的特征名称
            feature_importance: 特征重要性得分
        """
        print("=== 嵌入法特征选择 ===")
        print(f"原始特征数量: {X.shape[1]}")
        
        # 初始化随机森林模型
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        # 训练模型
        rf.fit(X, y)
        
        # 获取特征重要性
        feature_importance = rf.feature_importances_
        
        # 创建特征重要性DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        # 根据阈值筛选特征
        important_features = importance_df[
            importance_df['importance'] > self.importance_threshold
        ]
        
        # 如果重要特征超过最大数量，选择前N个
        if len(important_features) > self.max_features:
            important_features = important_features.head(self.max_features)
            
        selected_features = important_features['feature'].tolist()
        
        print(f"重要性阈值: {self.importance_threshold}")
        print(f"选中特征数量: {len(selected_features)}")
        print(f"特征重要性范围: {feature_importance.min():.4f} - {feature_importance.max():.4f}")
        
        self.selected_features = selected_features
        self.feature_importance = importance_df
        
        return selected_features, importance_df
    
    def multi_target_feature_selection(self, X, y, feature_names, channel_df):
        """
        多目标特征选择
        针对14个销售渠道进行特征选择
        
        Args:
            X: 特征矩阵
            y: 目标变量
            feature_names: 特征名称列表
            channel_df: 渠道数据框
            
        Returns:
            results: 特征选择结果
        """
        print("=== 多目标特征选择 ===")
        print(f"渠道数量: {channel_df.shape[1]}")
        
        # 定义渠道分类
        self._define_channel_categories()
        self._define_feature_groups()
        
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
        
        # 根据阈值筛选特征
        important_features = combined_df[
            combined_df['importance'] > self.importance_threshold
        ]
        
        if len(important_features) > self.max_features:
            important_features = important_features.head(self.max_features)
            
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
            'importance_threshold': self.importance_threshold
        }
        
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
        
        # 分析每个特征组的重要性
        group_importance = {}
        group_counts = {}
        
        for group_name, group_features in self.feature_groups.items():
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
            '总特征数量': [len(features) for features in self.feature_groups.values()],
            '选中比例': [count/len(features) for count, features in 
                        zip(group_counts.values(), self.feature_groups.values())],
            '综合重要性': list(group_importance.values())
        }).sort_values('综合重要性', ascending=False)
        
        print("特征组分析结果:")
        print(group_analysis)
        
        return group_analysis
    
    def plot_feature_importance(self, results, save_path=None):
        """
        绘制特征重要性图
        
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
        channel_categories = self.channel_categories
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
    
    def generate_feature_selection_report(self, results, save_path=None):
        """
        生成特征选择报告
        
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
        for category, channels in self.channel_categories.items():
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
    
    def get_selected_features_data(self, X, feature_names):
        """
        获取筛选后的特征数据
        
        Args:
            X: 原始特征矩阵
            feature_names: 原始特征名称列表
            
        Returns:
            X_selected: 筛选后的特征矩阵
            selected_feature_names: 筛选后的特征名称列表
        """
        if self.selected_features is None:
            raise ValueError("请先运行特征选择方法")
        
        # 获取选中特征的索引
        selected_indices = []
        selected_feature_names = []
        
        for feature in self.selected_features:
            if feature in feature_names:
                idx = feature_names.index(feature)
                selected_indices.append(idx)
                selected_feature_names.append(feature)
        
        # 提取选中的特征
        X_selected = X[:, selected_indices]
        
        print(f"特征筛选完成: {X.shape[1]} -> {X_selected.shape[1]}")
        
        return X_selected, selected_feature_names


def main():

    
    # 这里可以添加测试代码
    # 实际使用时需要传入真实的数据
    pass


if __name__ == "__main__":
    main()

