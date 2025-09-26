# -*- coding: utf-8 -*-
"""
检查每个特征在各个方法中的表现
"""

from feature_selector import FeatureSelector
import pandas as pd
import numpy as np

def check_all_features():
    """检查所有特征在各个方法中的表现"""
    print("=== 检查所有特征表现 ===")
    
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
        print(f"特征名称: {feature_names}")
        
        # 检查"常居地"是否在特征列表中
        if '常居地' in feature_names:
            print("✓ '常居地' 特征存在于处理后的数据中")
            changju_index = feature_names.index('常居地')
            print(f"  '常居地' 在特征列表中的索引: {changju_index}")
        else:
            print("✗ '常居地' 特征不存在于处理后的数据中")
            print("可能的原因:")
            print("1. 在数据预处理过程中被过滤掉了")
            print("2. 该特征的所有值都是缺失值")
            print("3. 该特征在数据加载时出现问题")
        
        # 定义所有方法
        methods = {
            'Random Forest': selector.method1_random_forest,
            'Lasso': selector.method2_lasso,
            'Mutual Information': selector.method3_mutual_info,
            'F-test': selector.method4_f_test,
            'ElasticNet': selector.method5_elastic_net,
            'RFECV': selector.method6_rfecv
        }
        
        # 检查每个方法中"常居地"的表现
        print("\n=== 检查'常居地'在各方法中的表现 ===")
        for method_name, method_func in methods.items():
            try:
                scores = method_func(X, y)
                normalized_scores = (scores - np.min(scores)) / (np.max(scores) - np.min(scores)) if np.max(scores) > np.min(scores) else np.zeros(len(scores))
                
                if '常居地' in feature_names:
                    changju_index = feature_names.index('常居地')
                    changju_score = normalized_scores[changju_index]
                    print(f"{method_name}: 常居地评分 = {changju_score:.6f}")
                else:
                    print(f"{method_name}: 常居地不在特征列表中")
                    
            except Exception as e:
                print(f"{method_name}: 执行失败 - {e}")
        
        # 检查原始数据中"常居地"的情况
        print("\n=== 检查原始数据中'常居地'的情况 ===")
        if hasattr(selector, 'processed_df') and selector.processed_df is not None:
            if '常居地' in selector.processed_df.columns:
                changju_data = selector.processed_df['常居地']
                print(f"常居地数据统计:")
                print(f"  总数据量: {len(changju_data)}")
                print(f"  缺失值数量: {changju_data.isnull().sum()}")
                print(f"  唯一值数量: {changju_data.nunique()}")
                print(f"  唯一值: {changju_data.unique()}")
                print(f"  数据类型: {changju_data.dtype}")
            else:
                print("原始数据中也没有'常居地'列")
        else:
            print("无法访问原始数据")
        
        # 检查数据加载过程
        print("\n=== 检查数据加载过程 ===")
        try:
            raw_df = pd.read_excel('select.xlsx')
            print(f"原始Excel文件列数: {len(raw_df.columns)}")
            print(f"原始Excel文件是否包含'常居地': {'常居地' in raw_df.columns}")
            if '常居地' in raw_df.columns:
                changju_raw = raw_df['常居地']
                print(f"原始常居地数据统计:")
                print(f"  总数据量: {len(changju_raw)}")
                print(f"  缺失值数量: {changju_raw.isnull().sum()}")
                print(f"  唯一值: {changju_raw.unique()}")
        except Exception as e:
            print(f"读取原始Excel文件失败: {e}")
        
    except Exception as e:
        print(f"检查失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_all_features()
