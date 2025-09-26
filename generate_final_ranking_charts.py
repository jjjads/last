# -*- coding: utf-8 -*-
"""
生成包含所有特征（包括常居地）的特征重要性排名图
"""

from feature_selector import FeatureSelector
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def generate_final_ranking_charts():
    """生成最终的特征重要性排名图"""
    print("=== 生成最终特征重要性排名图 ===")
    
    try:
        # 创建特征选择器
        selector = FeatureSelector('select.xlsx')
        print("特征选择器创建成功")
        
        # 先加载和处理数据
        print("加载和处理数据...")
        selector.load_and_process_data()
        
        # 获取数据
        X, y, feature_names = selector.create_pseudo_labels()
        print(f"处理后的特征数量: {len(feature_names)}")
        
        # 检查"常居地"是否存在
        if '常居地' in feature_names:
            changju_index = feature_names.index('常居地')
            print(f"✓ '常居地' 特征存在，索引: {changju_index}")
        else:
            print("✗ '常居地' 特征不存在")
            return
        
        # 定义所有方法
        methods = {
            'Random Forest': selector.method1_random_forest,
            'Lasso': selector.method2_lasso,
            'Mutual Information': selector.method3_mutual_info,
            'F-test': selector.method4_f_test,
            'ElasticNet': selector.method5_elastic_net,
            'RFECV': selector.method6_rfecv
        }
        
        # 为每个方法生成排名图
        for method_name, method_func in methods.items():
            print(f"\n--- 生成 {method_name} 排名图 ---")
            generate_single_ranking_chart(method_name, method_func, X, y, feature_names)
        
        print("\n=== 所有排名图生成完成 ===")
        
    except Exception as e:
        print(f"生成排名图失败: {e}")
        import traceback
        traceback.print_exc()

def generate_single_ranking_chart(method_name, method_func, X, y, feature_names):
    """为单个方法生成特征重要性排名图"""
    try:
        # 获取方法评分
        scores = method_func(X, y)
        normalized_scores = (scores - np.min(scores)) / (np.max(scores) - np.min(scores)) if np.max(scores) > np.min(scores) else np.zeros(len(scores))
        
        # 创建特征重要性DataFrame并排序
        feature_importance_df = pd.DataFrame({
            '特征名称': feature_names,
            '标准化评分': normalized_scores
        }).sort_values('标准化评分', ascending=True)
        
        # 创建图表
        plt.figure(figsize=(18, 14))
        
        # 生成水平条形图
        bars = plt.barh(range(len(feature_importance_df)), feature_importance_df['标准化评分'])
        plt.yticks(range(len(feature_importance_df)), feature_importance_df['特征名称'], fontsize=8)
        plt.xlabel('标准化评分', fontsize=12)
        plt.title(f'{method_name} 特征重要性排名 (共{len(feature_importance_df)}个特征)', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # 添加颜色渐变
        colors = plt.cm.viridis(feature_importance_df['标准化评分'])
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        # 特别标记"常居地"特征
        if '常居地' in feature_importance_df['特征名称'].values:
            changju_row = feature_importance_df[feature_importance_df['特征名称'] == '常居地']
            if not changju_row.empty:
                changju_index = changju_row.index[0]
                changju_score = changju_row['标准化评分'].iloc[0]
                
                # 高亮显示"常居地"
                bars[changju_index].set_color('red')
                bars[changju_index].set_alpha(0.8)
                
                # 添加标注
                plt.annotate(f'常居地: {changju_score:.4f}', 
                           xy=(changju_score, changju_index), 
                           xytext=(changju_score + 0.1, changju_index),
                           arrowprops=dict(arrowstyle='->', color='red', lw=2),
                           fontsize=10, color='red', fontweight='bold')
        
        # 添加网格
        plt.grid(True, alpha=0.3, axis='x')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        filename = f'{method_name.replace(" ", "_")}_final_ranking.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"{method_name} 排名图已保存到: {filename}")
        
        # 打印前10个最重要的特征
        print(f"\n{method_name} 前10个最重要特征:")
        top_10 = feature_importance_df.tail(10)
        for i, (_, row) in enumerate(top_10.iterrows(), 1):
            marker = " ← 常居地" if row['特征名称'] == '常居地' else ""
            print(f"{i:2d}. {row['特征名称']} (评分: {row['标准化评分']:.4f}){marker}")
        
        # 检查"常居地"的排名
        changju_rank = len(feature_importance_df) - feature_importance_df[feature_importance_df['特征名称'] == '常居地'].index[0]
        changju_score = feature_importance_df[feature_importance_df['特征名称'] == '常居地']['标准化评分'].iloc[0]
        print(f"常居地排名: 第{changju_rank}位 (共{len(feature_importance_df)}个特征)")
        print(f"常居地评分: {changju_score:.4f}")
        
        return feature_importance_df
        
    except Exception as e:
        print(f"生成 {method_name} 排名图失败: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    generate_final_ranking_charts()
