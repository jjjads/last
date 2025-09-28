"""
鲜食葡萄购买渠道特征筛选系统演示
"""

from data_processing.channel_feature_selection import ChannelFeatureSelector

def demo_basic_usage():
    """
    演示基本使用方法
    """
    print("🍇 鲜食葡萄购买渠道特征筛选系统演示")
    print("=" * 50)

    # 1. 创建特征选择器
    print("\n1. 创建特征选择器")
    selector = ChannelFeatureSelector(importance_threshold=0.02)
    print("   ✓ 特征选择器创建完成")
    print(f"   ✓ 重要性阈值: {selector.importance_threshold}")

    # 2. 加载和预处理数据
    print("\n2. 加载和预处理数据")
    if selector.load_data():
        print("   ✓ 数据加载成功")
        selector.preprocess_data()
        print("   ✓ 数据预处理完成")
        selector.encode_features()
        print("   ✓ 特征编码完成")
        print(f"   ✓ 总特征数: {len(selector.feature_names)}")
    else:
        print("   ✗ 数据加载失败")
        return

    # 3. 特征选择
    print("\n3. 执行特征选择")
    results = selector.select_features()
    print("   ✓ 特征选择完成")
    print(f"   ✓ 选中特征数: {len(results['selected_features'])}")
    print(f"   ✓ 筛选比例: {len(results['selected_features'])/len(selector.feature_names)*100:.1f}%")

    # 4. 显示结果
    print("\n4. 显示关键结果")
    print("   所有原始特征重要性:")
    # 按重要性排序显示原始特征
    sorted_original_features = sorted(results['original_feature_importance'].items(), 
                                    key=lambda x: x[1], reverse=True)
    for i, (feature, importance) in enumerate(sorted_original_features, 1):
        print(f"   {i:3d}. {feature} ({importance:.4f})")
    
    # 显示选中特征
    print(f"\n   选中的原始特征 ({len(results['selected_original_features'])}个):")
    for i, feature in enumerate(results['selected_original_features'], 1):
        importance = results['original_feature_importance'][feature]
        print(f"   {i:2d}. {feature} ({importance:.4f})")

    # 5. 特征组分析
    print("\n5. 特征组分析")
    group_analysis = selector.analyze_feature_groups()
    print("   各特征组选中情况:")
    for _, row in group_analysis.iterrows():
        print(f"   {row['特征组']}: {row['选中原始特征数量']}/{row['总原始特征数量']} "
              f"({row['选中比例']:.1%}), 重要性: {row['综合重要性']:.4f}")
    # 6. 生成报告和图表
    print("\n6. 生成报告和图表")
    import os
    os.makedirs('result', exist_ok=True)
    selector.generate_report(save_path='result/channel_demo_report.txt')
    print("   ✓ 分析报告已保存")
    selector.plot_feature_importance(save_path='result/channel_demo_importance.png')
    print("   ✓ 特征重要性图已保存")
    selector.plot_all_feature_importance(save_path='result/channel_demo_all_features.png')
    print("   ✓ 所有特征重要性图已保存")

    # 7. 获取筛选后的数据
    print("\n7. 获取筛选后的数据")
    X_selected, feature_names = selector.get_selected_data()
    print(f"   ✓ 筛选后特征矩阵: {X_selected.shape}")
    print(f"   ✓ 筛选后特征数: {len(feature_names)}")
    
    # 8. 保存筛选后的数据
    print("\n8. 保存筛选后的数据")
    import pandas as pd
    import os
    
    # 创建结果目录
    os.makedirs('result', exist_ok=True)
    
    # 保存筛选后的数据
    selected_df = pd.DataFrame(X_selected, columns=feature_names)
    output_file = 'result/selected_features.xlsx'
    selected_df.to_excel(output_file, index=False)
    print(f"   ✓ 筛选后数据已保存: {output_file}")
    print(f"   ✓ 数据形状: {selected_df.shape}")

    print("\n" + "=" * 50)
    print("🎉 演示完成！")
    print("\n生成的文件:")
    print("  📊 result/channel_demo_report.txt - 分析报告")
    print("  📈 result/channel_demo_importance.png - 特征重要性图")
    print("  📈 result/channel_demo_all_features.png - 所有特征重要性图")
    print("  📁 result/selected_features.xlsx - 筛选后数据")

if __name__ == "__main__":
    demo_basic_usage()
