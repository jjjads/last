# -*- coding: utf-8 -*-
"""
调试数据预处理过程，找出"常居地"消失的原因
"""

import pandas as pd
import numpy as np

def debug_data_processing():
    """调试数据预处理过程"""
    print("=== 调试数据预处理过程 ===")
    
    try:
        # 1. 读取原始数据
        print("1. 读取原始Excel文件...")
        df = pd.read_excel('select.xlsx')
        print(f"原始数据形状: {df.shape}")
        print(f"原始列名: {df.columns.tolist()}")
        
        # 检查"常居地"列
        if '常居地' in df.columns:
            print(f"✓ '常居地' 存在于原始数据中")
            changju_data = df['常居地']
            print(f"  常居地数据类型: {changju_data.dtype}")
            print(f"  常居地唯一值: {changju_data.unique()}")
            print(f"  常居地缺失值数量: {changju_data.isnull().sum()}")
            print(f"  常居地-3值数量: {(changju_data == -3).sum()}")
        else:
            print("✗ '常居地' 不存在于原始数据中")
            return
        
        # 2. 模拟数据预处理过程
        print("\n2. 模拟数据预处理过程...")
        processed_df = df.copy()
        
        # 定义变量类型（与feature_selector.py中相同）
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
        
        print(f"分类特征数量: {len(categorical_features)}")
        print(f"有序特征数量: {len(ordinal_features)}")
        print(f"多选特征数量: {len(multi_choice_features)}")
        print(f"收入特征数量: {len(income_features)}")
        
        # 3. 检查每个特征的处理过程
        print("\n3. 检查'常居地'的处理过程...")
        
        if '常居地' in processed_df.columns:
            print("✓ '常居地' 在处理前存在")
            
            # 检查常居地的数据
            changju_before = processed_df['常居地'].copy()
            print(f"  处理前常居地数据统计:")
            print(f"    总数量: {len(changju_before)}")
            print(f"    唯一值: {changju_before.unique()}")
            print(f"    缺失值: {changju_before.isnull().sum()}")
            print(f"    -3值数量: {(changju_before == -3).sum()}")
            
            # 模拟处理过程
            print("\n  开始处理'常居地'...")
            
            # 检查是否在categorical_features中
            if '常居地' in categorical_features:
                print("  ✓ '常居地' 在分类特征列表中")
                
                # 处理缺失值
                mode_val = processed_df['常居地'][processed_df['常居地'] != -3].mode()
                if len(mode_val) > 0:
                    processed_df['常居地'] = processed_df['常居地'].replace(-3, mode_val.iloc[0])
                    print(f"  ✓ 用众数 {mode_val.iloc[0]} 替换-3值")
                else:
                    print("  ⚠ 没有找到有效的众数值")
                
                # 检查处理后的数据
                changju_after = processed_df['常居地']
                print(f"  处理后常居地数据统计:")
                print(f"    总数量: {len(changju_after)}")
                print(f"    唯一值: {changju_after.unique()}")
                print(f"    缺失值: {changju_after.isnull().sum()}")
                print(f"    -3值数量: {(changju_after == -3).sum()}")
                
            else:
                print("  ✗ '常居地' 不在分类特征列表中")
        else:
            print("✗ '常居地' 在处理前就不存在")
        
        # 4. 检查最终的数据形状
        print(f"\n4. 最终数据形状: {processed_df.shape}")
        print(f"最终列名: {processed_df.columns.tolist()}")
        
        if '常居地' in processed_df.columns:
            print("✓ '常居地' 在最终数据中存在")
        else:
            print("✗ '常居地' 在最终数据中不存在")
        
        # 5. 检查是否有其他问题
        print("\n5. 检查可能的问题...")
        
        # 检查列名是否完全匹配
        all_expected_features = categorical_features + ordinal_features + multi_choice_features + income_features
        print(f"预期特征总数: {len(all_expected_features)}")
        print(f"实际数据列数: {len(processed_df.columns)}")
        
        missing_features = set(all_expected_features) - set(processed_df.columns)
        extra_features = set(processed_df.columns) - set(all_expected_features)
        
        if missing_features:
            print(f"缺失的特征: {missing_features}")
        if extra_features:
            print(f"多余的特征: {extra_features}")
        
    except Exception as e:
        print(f"调试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_data_processing()
