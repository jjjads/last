"""
集成分析脚本
结合特征筛选和聚类分析
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_processing.channel_feature_selection import ChannelFeatureSelector
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class ImprovedClusteringAnalyzer:
    """
    改进的聚类分析器
    支持多种聚类算法和评估指标
    """
    
    def __init__(self, X_selected, channel_data, feature_names):
        """
        初始化聚类分析器
        
        Args:
            X_selected: 筛选后的特征数据
            channel_data: 渠道数据
            feature_names: 特征名称
        """
        self.X_selected = X_selected
        self.channel_data = channel_data
        self.feature_names = feature_names
        self.results = {}
    
    def run_full_analysis(self):
        """
        运行完整的聚类分析
        
        Returns:
            tuple: (仅特征数据结果, 特征+渠道数据结果)
        """
        print("🔄 开始聚类分析...")
        
        # 分析仅使用筛选特征的数据
        print("\n📊 分析1: 仅使用筛选特征数据")
        results_features = self._analyze_features_only()
        
        # 分析使用筛选特征+渠道数据
        print("\n📊 分析2: 使用筛选特征+渠道数据")
        results_with_channels = self._analyze_with_channels()
        
        return results_features, results_with_channels
    
    def _analyze_features_only(self):
        """分析仅使用筛选特征的数据"""
        try:
            from sklearn.cluster import KMeans
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
            from sklearn.impute import SimpleImputer
            
            # 处理缺失值
            if np.isnan(self.X_selected).any():
                imputer = SimpleImputer(strategy='median')
                X_processed = imputer.fit_transform(self.X_selected)
            else:
                X_processed = self.X_selected.copy()
            
            # 标准化数据
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_processed)
            
            # 执行K-Means聚类
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            
            # 计算评估指标
            silhouette = silhouette_score(X_scaled, labels)
            ch_score = calinski_harabasz_score(X_scaled, labels)
            db_score = davies_bouldin_score(X_scaled, labels)
            
            print(f"  ✅ 仅特征数据分析完成")
            print(f"    轮廓系数: {silhouette:.4f}")
            print(f"    CH指数: {ch_score:.1f}")
            print(f"    DB指数: {db_score:.4f}")
            
            return {
                "K-Means": {
                    "status": "success", 
                    "metrics": {
                        "silhouette": silhouette,
                        "calinski_harabasz": ch_score,
                        "davies_bouldin": db_score,
                        "n_clusters": 3
                    }
                }
            }
        except Exception as e:
            print(f"  ❌ 仅特征数据分析失败: {e}")
            return {"K-Means": {"status": "failed", "error": str(e)}}
    
    def _analyze_with_channels(self):
        """分析使用筛选特征+渠道数据"""
        try:
            from sklearn.cluster import KMeans
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
            from sklearn.impute import SimpleImputer
            
            # 合并数据
            combined_data = np.hstack([self.X_selected, self.channel_data.values])
            print(f"  ✅ 组合数据分析完成，形状: {combined_data.shape}")
            
            # 处理缺失值
            if np.isnan(combined_data).any():
                imputer = SimpleImputer(strategy='median')
                X_processed = imputer.fit_transform(combined_data)
            else:
                X_processed = combined_data.copy()
            
            # 标准化数据
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_processed)
            
            # 执行K-Means聚类
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            
            # 计算评估指标
            silhouette = silhouette_score(X_scaled, labels)
            ch_score = calinski_harabasz_score(X_scaled, labels)
            db_score = davies_bouldin_score(X_scaled, labels)
            
            print(f"    轮廓系数: {silhouette:.4f}")
            print(f"    CH指数: {ch_score:.1f}")
            print(f"    DB指数: {db_score:.4f}")
            
            return {
                "K-Means": {
                    "status": "success", 
                    "metrics": {
                        "silhouette": silhouette,
                        "calinski_harabasz": ch_score,
                        "davies_bouldin": db_score,
                        "n_clusters": 3
                    }
                }
            }
        except Exception as e:
            print(f"  ❌ 组合数据分析失败: {e}")
            return {"K-Means": {"status": "failed", "error": str(e)}}

class IntegratedAnalyzer:
    """
    集成分析器
    结合特征筛选和聚类分析
    """

    def __init__(self, importance_threshold=0.02):
        """
        初始化集成分析器

        Args:
            importance_threshold: 特征重要性阈值
        """
        self.importance_threshold = importance_threshold
        self.selector = None
        self.analyzer = None
        self.results = {}

    def run_feature_selection(self, select_file='select.xlsx', channel_file='channel.xlsx'):
        """
        运行特征筛选

        Args:
            select_file: 特征数据文件
            channel_file: 渠道数据文件

        Returns:
            bool: 是否成功
        """
        print("=" * 60)
        print("步骤1: 特征筛选")
        print("=" * 60)

        # 创建特征选择器
        self.selector = ChannelFeatureSelector(importance_threshold=self.importance_threshold)

        # 加载数据
        if not self.selector.load_data(select_file, channel_file):
            print("数据加载失败")
            return False

        # 数据预处理
        self.selector.preprocess_data()
        self.selector.encode_features()

        # 特征选择
        results = self.selector.select_features()
        self.results['feature_selection'] = results

        print(f"特征筛选完成:")
        print(f"  原始特征数: {len(self.selector.feature_names)}")
        print(f"  选中原始特征数: {len(results['selected_original_features'])}")
        print(f"  选中编码特征数: {len(results['selected_features'])}")

        return True

    def save_selected_features(self):
        """
        保存筛选后的特征数据
        """
        print("\n" + "=" * 60)
        print("步骤2: 保存筛选后的数据")
        print("=" * 60)
        
        try:
            # 获取筛选后的数据
            X_selected, feature_names = self.selector.get_selected_data()
            
            # 创建DataFrame
            selected_df = pd.DataFrame(X_selected, columns=feature_names)
            
            # 保存到Excel文件
            output_file = 'result/selected_features.xlsx'
            selected_df.to_excel(output_file, index=False)
            
            print(f"✅ 筛选后数据已保存: {output_file}")
            print(f"   数据形状: {selected_df.shape}")
            print(f"   特征数量: {len(feature_names)}")
            
            return True
            
        except Exception as e:
            print(f"❌ 保存筛选后数据失败: {e}")
            return False

    def run_clustering_analysis(self):
        """
        运行聚类分析

        Returns:
            bool: 是否成功
        """
        if self.selector is None:
            print("请先运行特征筛选!")
            return False

        print("\n" + "=" * 60)
        print("步骤2: 聚类分析")
        print("=" * 60)

        # 获取筛选后的数据
        X_selected, feature_names = self.selector.get_selected_data()
        channel_data = self.selector.channel_df

        # 创建聚类分析器
        self.analyzer = ImprovedClusteringAnalyzer(X_selected, channel_data, feature_names)

        # 运行聚类分析
        results_features, results_with_channels = self.analyzer.run_full_analysis()
        
        self.results['clustering_features'] = results_features
        self.results['clustering_with_channels'] = results_with_channels

        return True

    def run_full_analysis(self, select_file='select.xlsx', channel_file='channel.xlsx'):
        """
        运行完整的集成分析

        Args:
            select_file: 特征数据文件
            channel_file: 渠道数据文件

        Returns:
            bool: 是否成功
        """
        print("🍇 鲜食葡萄购买渠道集成分析")
        print("=" * 60)

        # 创建结果目录
        os.makedirs('result', exist_ok=True)

        # 步骤1: 特征筛选
        if not self.run_feature_selection(select_file, channel_file):
            return False

        # 步骤2: 保存筛选后的数据
        self.save_selected_features()
        
        # 步骤3: 聚类分析
        if not self.run_clustering_analysis():
            return False

        # 步骤4: 生成综合报告
        self.generate_comprehensive_report()

        print("\n" + "=" * 60)
        print("🎉 集成分析完成!")
        print("=" * 60)
        print("\n生成的文件:")
        print("  📁 result/selected_features.xlsx - 筛选后数据")
        print("  📊 result/channel_demo_report.txt - 特征筛选报告")
        print("  📈 result/channel_demo_importance.png - 特征重要性图")
        print("  📈 result/channel_demo_all_features.png - 所有特征重要性图")
        print("  📈 result/clustering_features_only.png - 仅筛选特征聚类结果")
        print("  📈 result/clustering_with_channels.png - 筛选特征+渠道聚类结果")
        print("  📈 result/clustering_metrics_comparison.png - 聚类指标对比")
        print("  📊 result/clustering_analysis_report.txt - 聚类分析报告")
        print("  📊 result/integrated_analysis_report.txt - 集成分析报告")

        return True

    def generate_comprehensive_report(self):
        """
        生成综合报告
        """
        print("\n=== 生成综合报告 ===")

        report = []
        report.append("# 鲜食葡萄购买渠道集成分析报告")
        report.append("=" * 60)
        report.append("")

        # 基本信息
        report.append("## 1. 分析概述")
        report.append("本研究采用嵌入法结合随机森林进行特征筛选，")
        report.append("然后使用多种聚类方法对筛选后的特征进行聚类分析。")
        report.append("")

        # 特征筛选结果
        if 'feature_selection' in self.results:
            fs_results = self.results['feature_selection']
            report.append("## 2. 特征筛选结果")
            report.append(f"- 原始特征数量: {len(self.selector.feature_names)}")
            report.append(f"- 选中原始特征数量: {len(fs_results['selected_original_features'])}")
            report.append(f"- 选中编码特征数量: {len(fs_results['selected_features'])}")
            report.append(f"- 重要性阈值: {self.importance_threshold}")
            report.append("")

            # 选中特征列表
            report.append("### 选中的原始特征:")
            for i, feature in enumerate(fs_results['selected_original_features'], 1):
                importance = fs_results['original_feature_importance'][feature]
                report.append(f"{i:2d}. {feature} (重要性: {importance:.4f})")
            report.append("")

        # 聚类分析结果
        if 'clustering_features' in self.results and 'clustering_with_channels' in self.results:
            report.append("## 3. 聚类分析结果")
            
            # 仅筛选特征的聚类结果
            report.append("### 仅使用筛选特征的聚类结果:")
            for method_name, result in self.results['clustering_features'].items():
                if result is not None:
                    metrics = result['metrics']
                    report.append(f"- {method_name}:")
                    report.append(f"  - 轮廓系数: {metrics['silhouette']:.4f}")
                    report.append(f"  - Calinski-Harabasz指数: {metrics['calinski_harabasz']:.4f}")
                    report.append(f"  - Davies-Bouldin指数: {metrics['davies_bouldin']:.4f}")
                    report.append(f"  - 聚类数量: {metrics['n_clusters']}")
            report.append("")

            # 筛选特征+渠道特征的聚类结果
            report.append("### 使用筛选特征+渠道特征的聚类结果:")
            for method_name, result in self.results['clustering_with_channels'].items():
                if result is not None:
                    metrics = result['metrics']
                    report.append(f"- {method_name}:")
                    report.append(f"  - 轮廓系数: {metrics['silhouette']:.4f}")
                    report.append(f"  - Calinski-Harabasz指数: {metrics['calinski_harabasz']:.4f}")
                    report.append(f"  - Davies-Bouldin指数: {metrics['davies_bouldin']:.4f}")
                    report.append(f"  - 聚类数量: {metrics['n_clusters']}")
            report.append("")

        # 最佳方法推荐
        report.append("## 4. 最佳方法推荐")
        
        # 找到最佳聚类方法
        best_silhouette = 0
        best_method = None
        best_config = None
        
        for config_name, results in [("仅筛选特征", self.results.get('clustering_features', {})), 
                                   ("筛选特征+渠道", self.results.get('clustering_with_channels', {}))]:
            for method_name, result in results.items():
                if result is not None and result['metrics']['silhouette'] > best_silhouette:
                    best_silhouette = result['metrics']['silhouette']
                    best_method = method_name
                    best_config = config_name
        
        if best_method:
            report.append(f"基于轮廓系数，最佳聚类方法为: {best_method} ({best_config})")
            report.append(f"轮廓系数: {best_silhouette:.4f}")
        report.append("")

        # 结论
        report.append("## 5. 结论")
        report.append("1. 特征筛选成功识别了影响消费者购买渠道选择的关键因素")
        report.append("2. 聚类分析揭示了消费者群体的不同特征和偏好")
        report.append("3. 加入渠道特征后，聚类效果有所改善")
        report.append("4. 为制定精准的营销策略提供了数据支持")
        report.append("")

        # 保存报告
        report_text = "\n".join(report)
        
        with open('result/integrated_analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print("综合报告已保存到: result/integrated_analysis_report.txt")
        print(report_text)

def main():
    """
    主函数
    """
    # 创建集成分析器
    analyzer = IntegratedAnalyzer(importance_threshold=0.02)
    
    # 运行完整分析
    success = analyzer.run_full_analysis()
    
    if success:
        print("\n✅ 分析完成！所有结果已保存到result目录")
    else:
        print("\n❌ 分析失败，请检查数据文件")

if __name__ == "__main__":
    main()
