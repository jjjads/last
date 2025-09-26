# -*- coding: utf-8 -*-
"""
分别展示每个单独方法的特征重要性排序图
"""

from feature_selector import FeatureSelector
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def individual_method_analysis():
    """分别展示每个方法的特征重要性"""
    print("=== 单独方法特征重要性分析 ===")
    
    try:
        # 创建特征选择器
        selector = FeatureSelector('select.xlsx')
        print("特征选择器创建成功")
        
        # 先加载和处理数据
        print("加载和处理数据...")
        selector.load_and_process_data()
        
        # 获取数据
        X, y, feature_names = selector.create_pseudo_labels()
        
        # 定义所有方法
        methods = {
            'Random Forest': selector.method1_random_forest,
            'Lasso': selector.method2_lasso,
            'Mutual Information': selector.method3_mutual_info,
            'F-test': selector.method4_f_test,
            'ElasticNet': selector.method5_elastic_net,
            'RFECV': selector.method6_rfecv
        }
        
        # 为每个方法生成单独的图表
        for method_name, method_func in methods.items():
            print(f"\n--- 生成 {method_name} 特征重要性图表 ---")
            generate_individual_method_chart(selector, method_name, method_func, X, y, feature_names)
        
        print("\n=== 所有单独方法分析完成 ===")
        
    except Exception as e:
        print(f"分析失败: {e}")
        import traceback
        traceback.print_exc()

def generate_individual_method_chart(selector, method_name, method_func, X, y, feature_names):
    """为单个方法生成特征重要性图表"""
    print(f"=== 生成 {method_name} 特征重要性图表 ===")
    
    try:
        # 获取方法评分
        scores = method_func(X, y)
        normalized_scores = selector.normalize_scores(scores)
        
        # 创建特征重要性DataFrame
        feature_importance_df = pd.DataFrame({
            '特征名称': feature_names,
            '原始评分': scores,
            '标准化评分': normalized_scores
        }).sort_values('标准化评分', ascending=True)
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        fig.suptitle(f'{method_name} 特征重要性分析', fontsize=16, fontweight='bold')
        
        # 1. 所有特征重要性排名
        ax1 = axes[0, 0]
        bars = ax1.barh(range(len(feature_importance_df)), feature_importance_df['标准化评分'])
        ax1.set_yticks(range(len(feature_importance_df)))
        ax1.set_yticklabels(feature_importance_df['特征名称'], fontsize=8)
        ax1.set_xlabel('标准化评分', fontsize=10)
        ax1.set_title(f'所有特征重要性排名 (共{len(feature_importance_df)}个特征)', fontsize=12)
        ax1.invert_yaxis()
        
        # 添加颜色渐变
        colors = plt.cm.viridis(feature_importance_df['标准化评分'])
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        # 2. 前20个特征详细排名
        ax2 = axes[0, 1]
        top_20 = feature_importance_df.tail(20)  # 取评分最高的20个
        bars2 = ax2.barh(range(len(top_20)), top_20['标准化评分'], color='skyblue', alpha=0.7)
        ax2.set_yticks(range(len(top_20)))
        ax2.set_yticklabels(top_20['特征名称'], fontsize=8)
        ax2.set_xlabel('标准化评分', fontsize=10)
        ax2.set_title('前20个重要特征', fontsize=12)
        ax2.invert_yaxis()
        
        # 添加数值标签
        for i, (bar, score) in enumerate(zip(bars2, top_20['标准化评分'])):
            ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{score:.3f}', va='center', fontsize=8)
        
        # 3. 特征重要性分布直方图
        ax3 = axes[1, 0]
        ax3.hist(feature_importance_df['标准化评分'], bins=20, alpha=0.7, 
                color='lightblue', edgecolor='black')
        ax3.axvline(feature_importance_df['标准化评分'].mean(), 
                   color='red', linestyle='--', label=f'平均值: {feature_importance_df["标准化评分"].mean():.3f}')
        ax3.axvline(feature_importance_df['标准化评分'].quantile(0.8), 
                   color='orange', linestyle='--', label=f'前20%分位: {feature_importance_df["标准化评分"].quantile(0.8):.3f}')
        ax3.set_xlabel('标准化评分', fontsize=10)
        ax3.set_ylabel('频次', fontsize=10)
        ax3.set_title('特征重要性分布', fontsize=12)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 统计信息
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # 计算统计信息
        max_score = feature_importance_df['标准化评分'].max()
        min_score = feature_importance_df['标准化评分'].min()
        mean_score = feature_importance_df['标准化评分'].mean()
        std_score = feature_importance_df['标准化评分'].std()
        median_score = feature_importance_df['标准化评分'].median()
        
        # 找出最重要的特征
        top_feature = feature_importance_df.loc[feature_importance_df['标准化评分'].idxmax(), '特征名称']
        top_score = feature_importance_df['标准化评分'].max()
        
        # 找出最不重要的特征
        bottom_feature = feature_importance_df.loc[feature_importance_df['标准化评分'].idxmin(), '特征名称']
        bottom_score = feature_importance_df['标准化评分'].min()
        
        stats_text = f"""
        {method_name} 统计信息
        
        评分统计:
        最高评分: {max_score:.4f}
        最低评分: {min_score:.4f}
        平均评分: {mean_score:.4f}
        中位数评分: {median_score:.4f}
        标准差: {std_score:.4f}
        
        特征分析:
        最重要特征: {top_feature}
        最高评分: {top_score:.4f}
        
        最不重要特征: {bottom_feature}
        最低评分: {bottom_score:.4f}
        
        评分分布:
        前20%特征数: {len(feature_importance_df[feature_importance_df['标准化评分'] >= feature_importance_df['标准化评分'].quantile(0.8)])}
        后20%特征数: {len(feature_importance_df[feature_importance_df['标准化评分'] <= feature_importance_df['标准化评分'].quantile(0.2)])}
        
        方法特点:
        {get_method_description(method_name)}
        """
        
        ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", 
                facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(f'{method_name.replace(" ", "_")}_feature_importance.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"{method_name} 特征重要性图表已保存到: {method_name.replace(' ', '_')}_feature_importance.png")
        
        # 打印前10个最重要的特征
        print(f"\n{method_name} 前10个最重要特征:")
        top_10 = feature_importance_df.tail(10)
        for i, (_, row) in enumerate(top_10.iterrows(), 1):
            print(f"{i:2d}. {row['特征名称']} (评分: {row['标准化评分']:.4f})")
        
        return feature_importance_df
        
    except Exception as e:
        print(f"生成 {method_name} 图表失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def get_method_description(method_name):
    """获取方法描述"""
    descriptions = {
        'Random Forest': '基于树模型的集成方法，通过特征在树中的分裂重要性评估特征重要性',
        'Lasso': 'L1正则化线性回归，通过系数压缩进行特征选择，系数为0的特征被认为不重要',
        'Mutual Information': '互信息方法，衡量特征与目标变量之间的非线性关系强度',
        'F-test': 'F检验方法，基于方差分析评估特征与目标变量的线性关系',
        'ElasticNet': '弹性网络回归，结合L1和L2正则化，平衡特征选择和模型稳定性',
        'RFECV': '递归特征消除交叉验证，通过逐步移除特征并交叉验证确定最优特征子集'
    }
    return descriptions.get(method_name, '未知方法')

if __name__ == "__main__":
    individual_method_analysis()
