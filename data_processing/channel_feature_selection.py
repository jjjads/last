"""
购买渠道特征筛选模块
基于论文2.3.1中描述的方法：嵌入法结合随机森林模型
专门用于鲜食葡萄购买渠道选择影响因素的特征筛选
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class ChannelFeatureSelector:
    """
    购买渠道特征选择器
    实现论文中描述的嵌入法结合随机森林的特征筛选方法
    """

    def __init__(self, importance_threshold=0.02, max_depth=8, random_state=42):
        """
        初始化特征选择器

        Args:
            importance_threshold: 特征重要性阈值，保留综合得分>threshold的特征
            max_depth: 随机森林中每棵树的最大深度
            random_state: 随机种子
        """
        self.importance_threshold = importance_threshold
        self.max_depth = max_depth
        self.random_state = random_state

        # 特征分组定义（基于论文表2-3）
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

        # 渠道分类定义（
        self.channel_categories = {
            '传统渠道': [
                '流动商贩/水果摊', '农贸市场/菜市场', '水果专卖店/小超市',
                '大型超市', '水果批发市场', '葡萄园采摘'
            ],
            '传统电商': [
                '淘宝/京东等综合电商平台', '拼多多等拼单电商平台',
                '"每日优鲜"等生鲜电商平台'
            ],
            '新兴电商': [
                '小红书/今日头条等分享平台', '抖音/快手等直播短视频平台',
                '微信朋友圈等社交平台', '社区/社群团购',
                '大型超市的线上下单外送平台'
            ]
        }

        # 存储结果
        self.selected_features = []
        self.feature_importance = {}
        self.channel_importance = {}
        self.results = {}

    def load_data(self, select_file='select.xlsx', channel_file='channel.xlsx'):
        """
        加载数据文件

        Args:
            select_file: 特征数据文件路径
            channel_file: 渠道数据文件路径

        Returns:
            bool: 加载是否成功
        """
        try:
            print("加载数据文件...")
            self.select_df = pd.read_excel(select_file)
            self.channel_df = pd.read_excel(channel_file)
            print(f"成功加载数据: select.xlsx {self.select_df.shape}, channel.xlsx {self.channel_df.shape}")
            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False

    def preprocess_data(self, missing_value=-3):
        """
        数据预处理：处理缺失值

        Args:
            missing_value: 缺失值标记
        """
        print("开始数据预处理...")

        # 处理缺失值
        print(f"处理缺失值，{missing_value}表示未填写...")

        # 统计缺失值
        missing_counts = (self.select_df == missing_value).sum()
        print("缺失值统计:")
        for col, count in missing_counts.items():
            if count > 0:
                print(f"  {col}: {count}个缺失值 ({count/len(self.select_df)*100:.1f}%)")

        # 用众数填充缺失值
        for col in self.select_df.columns:
            if col in self.select_df.columns:
                mode_value = self.select_df[col].mode()
                if len(mode_value) > 0:
                    self.select_df[col] = self.select_df[col].replace(missing_value, mode_value[0])
                else:
                    self.select_df[col] = self.select_df[col].replace(missing_value,
                                                                     self.select_df[col].median())

        print("数据预处理完成")

    def encode_features(self):
        """
        特征编码：处理分类变量
        基于论文表2-3的编码规则
        """
        print("开始特征编码...")

        encoded_df = self.select_df.copy()

        # 无序分类变量 - 独热编码
        nominal_vars = [
            '性别', '文化水平', '职业', '婚姻状况', '户口属性', '常居地',
            '紧密度', '香型', '香气强度', '肉质', '葡萄口味', '有无籽', '果粉', '剥皮难易度'
        ]

        print("编码无序分类变量:")
        for col in nominal_vars:
            if col in encoded_df.columns:
                dummies = pd.get_dummies(encoded_df[col], prefix=col)
                encoded_df = encoded_df.drop(col, axis=1)
                encoded_df = pd.concat([encoded_df, dummies], axis=1)
                print(f"  {col}: {len(dummies.columns)}个独热编码列")

        # 有序分类变量 - 直接使用数值型数据
        ordinal_vars = ['年龄', '家庭人口数', '人均月收入', '年食用量', '价位', '穗重']

        print("编码有序分类变量:")
        for col in ordinal_vars:
            if col in encoded_df.columns:
                # 检查数据是否已经是数值型
                if pd.api.types.is_numeric_dtype(encoded_df[col]):
                    # 已经是数值型，直接使用
                    print(f"  {col}: 范围 {encoded_df[col].min()}-{encoded_df[col].max()}")
                else:
                    # 转换为数值型
                    encoded_df[col] = pd.to_numeric(encoded_df[col], errors='coerce')
                    # 用中位数填充缺失值
                    encoded_df[col] = encoded_df[col].fillna(encoded_df[col].median())
                    print(f"  {col}: 范围 {encoded_df[col].min()}-{encoded_df[col].max()}")

        # 重要性评分变量（1-5分）
        importance_vars = [
            '果粒大小重要性', '果粒形状重要性', '色泽重要性', '香型重要性',
            '香气强度重要性', '肉质重要性', '酸甜度重要性', '有无籽重要性',
            '果粉重要性', '剥皮容易程度重要性', '价格重要性', '新鲜度重要性',
            '包装重要性', '品质重要性', '品种重要性', '销售环境重要性',
            '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
        ]

        print("处理重要性评分变量:")
        for col in importance_vars:
            if col in encoded_df.columns:
                # 确保为数值型，处理缺失值
                encoded_df[col] = pd.to_numeric(encoded_df[col], errors='coerce')
                encoded_df[col] = encoded_df[col].fillna(encoded_df[col].median())
                print(f"  {col}: 范围 {encoded_df[col].min()}-{encoded_df[col].max()}")

        # 多选题变量（01编码）
        multiple_choice_vars = [
            '小果粒', '中果粒', '大果粒', '特大果粒',
            '球型或近球型', '椭球型', '长指型', '圆柱型',
            '黄白色', '绿色', '黄绿色', '粉红色', '红色', '紫红色', '紫黑色'
        ]

        print("处理多选题变量:")
        for col in multiple_choice_vars:
            if col in encoded_df.columns:
                # 确保为数值型，0或1
                encoded_df[col] = pd.to_numeric(encoded_df[col], errors='coerce').fillna(0)
                encoded_df[col] = (encoded_df[col] > 0).astype(int)
                print(f"  {col}: {encoded_df[col].sum()}人选择")

        self.encoded_df = encoded_df
        self.feature_names = encoded_df.columns.tolist()

        print(f"特征编码完成，最终特征数: {len(self.feature_names)}")

    def select_features(self):
        """
        基于嵌入法和随机森林的特征选择
        按照论文2.3.1描述的方法进行特征筛选
        将独热编码后的特征按原始特征进行分组处理
        """
        print("开始特征选择...")
        print(f"使用随机森林，最大深度: {self.max_depth}")
        print(f"重要性阈值: {self.importance_threshold}")

        # 准备数据
        X = self.encoded_df.values
        
        # 检查并处理NaN值
        try:
            if np.isnan(X).any():
                print("发现NaN值，进行填充处理...")
                from sklearn.impute import SimpleImputer
                imputer = SimpleImputer(strategy='median')
                X = imputer.fit_transform(X)
                print("NaN值处理完成")
        except (TypeError, ValueError):
            # 如果无法检查NaN，直接进行填充处理
            print("进行数据清理和填充处理...")
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='median')
            X = imputer.fit_transform(X)
            print("数据清理完成")
        
        feature_names = self.feature_names

        # 为每个渠道训练随机森林模型
        channel_importance = {}

        print(f"分析 {self.channel_df.shape[1]} 个销售渠道...")

        for i, channel in enumerate(self.channel_df.columns):
            print(f"  处理渠道 {i+1}/{self.channel_df.shape[1]}: {channel}")

            # 获取该渠道的目标变量
            y_channel = self.channel_df.iloc[:, i].values

            # 跳过全为0的渠道（无选择该渠道的样本）
            if y_channel.sum() == 0:
                print(f"    跳过渠道 {channel} (无选择样本)")
                continue

            # 按8:2比例分割训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_channel, test_size=0.2, random_state=self.random_state, stratify=y_channel
            )

            # 训练随机森林模型
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=self.max_depth,
                random_state=self.random_state,
                n_jobs=-1
            )

            rf.fit(X_train, y_train)

            # 计算测试集准确率
            y_pred = rf.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            print(f"    模型准确率: {accuracy:.4f}")

            # 获取特征重要性（基于Gini指数）
            importance = rf.feature_importances_
            channel_importance[channel] = importance

        # 计算综合特征重要性
        if channel_importance:
            all_importance = np.array(list(channel_importance.values()))
            combined_importance = np.mean(all_importance, axis=0)
        else:
            print("警告：没有有效的渠道数据，使用零向量")
            combined_importance = np.zeros(len(feature_names))

        # 确保数组长度一致
        print(f"特征名称数量: {len(feature_names)}")
        print(f"重要性数组长度: {len(combined_importance)}")
        
        if len(feature_names) != len(combined_importance):
            print("警告：特征名称和重要性数组长度不匹配，进行调整...")
            min_len = min(len(feature_names), len(combined_importance))
            feature_names = feature_names[:min_len]
            combined_importance = combined_importance[:min_len]

        # 创建原始特征重要性映射（使用总和方法）
        original_feature_importance = self._group_encoded_features(feature_names, combined_importance, method='sum')
        
        # 根据原始特征重要性进行筛选
        important_original_features = []
        for original_feature, importance in original_feature_importance.items():
            if importance > self.importance_threshold:
                important_original_features.append(original_feature)

        # 获取选中原始特征对应的所有独热编码特征
        selected_encoded_features = []
        for original_feature in important_original_features:
            # 找到该原始特征对应的所有独热编码特征
            encoded_features = [f for f in feature_names if f.startswith(original_feature + '_') or f == original_feature]
            selected_encoded_features.extend(encoded_features)

        print(f"特征选择完成:")
        print(f"  原始特征数: {len(original_feature_importance)}")
        print(f"  选中原始特征数: {len(important_original_features)}")
        print(f"  选中编码特征数: {len(selected_encoded_features)}")
        print(f"  平均重要性得分: {np.mean(list(original_feature_importance.values())):.4f}")
        print(f"  聚合方法: 总和 (sum)")

        # 存储结果
        self.channel_importance = channel_importance
        self.original_feature_importance = original_feature_importance
        self.selected_original_features = important_original_features
        self.selected_features = selected_encoded_features
        
        # 创建编码特征重要性DataFrame（用于兼容性）
        combined_df = pd.DataFrame({
            'feature': feature_names,
            'importance': combined_importance
        }).sort_values('importance', ascending=False)
        self.feature_importance = combined_df

        return {
            'selected_features': selected_encoded_features,
            'selected_original_features': important_original_features,
            'original_feature_importance': original_feature_importance,
            'feature_importance': combined_df,
            'channel_importance': channel_importance,
            'threshold': self.importance_threshold
        }

    def _group_encoded_features(self, feature_names, importance_scores, method='max'):
        """
        将独热编码特征按原始特征进行分组，计算原始特征的重要性
        
        Args:
            feature_names: 编码后的特征名称列表
            importance_scores: 特征重要性得分列表
            method: 聚合方法 ('max', 'mean', 'sum')
            
        Returns:
            original_feature_importance: 原始特征重要性字典
        """
        original_feature_importance = {}
        original_feature_scores = {}  # 存储所有独热编码特征的重要性
        
        for feature_name, importance in zip(feature_names, importance_scores):
            # 提取原始特征名
            if '_' in feature_name:
                # 独热编码特征，提取原始特征名
                original_feature = '_'.join(feature_name.split('_')[:-1])
            else:
                # 非独热编码特征，直接使用
                original_feature = feature_name
            
            # 收集该原始特征的所有重要性得分
            if original_feature not in original_feature_scores:
                original_feature_scores[original_feature] = []
            original_feature_scores[original_feature].append(importance)
        
        # 根据选择的方法计算原始特征重要性
        for original_feature, scores in original_feature_scores.items():
            if method == 'max':
                # 最大值方法：取独热编码特征中重要性最高的
                original_feature_importance[original_feature] = max(scores)
            elif method == 'mean':
                # 平均值方法：取独热编码特征重要性的平均值
                original_feature_importance[original_feature] = np.mean(scores)
            elif method == 'sum':
                # 总和方法：取独热编码特征重要性的总和
                original_feature_importance[original_feature] = np.sum(scores)
            else:
                raise ValueError(f"未知的聚合方法: {method}")
        
        return original_feature_importance

    def analyze_feature_groups(self):
        """
        分析特征组的重要性
        按照论文中定义的三个特征组进行分析
        独热编码后的特征被视为一个整体特征

        Returns:
            group_analysis: 特征组分析结果
        """
        print("\n=== 特征组重要性分析 ===")

        selected_features = self.selected_features
        feature_importance = self.feature_importance

        # 定义原始特征到独热编码特征的映射
        original_to_encoded = {}
        for feature in feature_importance['feature']:
            # 提取原始特征名（去掉独热编码后缀）
            if '_' in feature:
                original_feature = '_'.join(feature.split('_')[:-1])
            else:
                original_feature = feature
            
            if original_feature not in original_to_encoded:
                original_to_encoded[original_feature] = []
            original_to_encoded[original_feature].append(feature)

        # 分析每个特征组的重要性
        group_importance = {}
        group_counts = {}
        group_original_counts = {}

        for group_name, group_features in self.feature_groups.items():
            # 计算该组中选中原始特征的重要性
            group_selected = []
            group_original_selected = []
            group_importance[group_name] = 0

            for original_feature in group_features:
                # 检查该原始特征是否被选中（通过其独热编码特征）
                encoded_features = original_to_encoded.get(original_feature, [original_feature])
                selected_encoded = [f for f in encoded_features if f in selected_features]
                
                if selected_encoded:
                    group_original_selected.append(original_feature)
                    group_selected.extend(selected_encoded)
                    
                    # 计算该原始特征的综合重要性（所有独热编码特征重要性的最大值）
                    max_importance = 0
                    for encoded_feature in selected_encoded:
                        if encoded_feature in feature_importance['feature'].values:
                            importance = feature_importance[
                                feature_importance['feature'] == encoded_feature
                            ]['importance'].iloc[0]
                            max_importance = max(max_importance, importance)
                    group_importance[group_name] += max_importance

            group_counts[group_name] = len(group_selected)
            group_original_counts[group_name] = len(group_original_selected)

        # 创建特征组分析结果
        group_analysis = pd.DataFrame({
            '特征组': list(group_importance.keys()),
            '选中原始特征数量': list(group_original_counts.values()),
            '总原始特征数量': [len(features) for features in self.feature_groups.values()],
            '选中比例': [count/len(features) for count, features in
                        zip(group_original_counts.values(), self.feature_groups.values())],
            '综合重要性': list(group_importance.values())
        }).sort_values('综合重要性', ascending=False)

        print("特征组分析结果:")
        print(group_analysis)

        return group_analysis

    def generate_report(self, save_path=None):
        """
        生成特征选择报告

        Args:
            save_path: 保存路径

        Returns:
            report: 报告文本
        """
        print("\n=== 生成特征选择报告 ===")

        report = []
        report.append("# 鲜食葡萄购买渠道选择影响因素特征筛选报告")
        report.append("=" * 60)
        report.append("")

        # 基本信息
        report.append("## 1. 基本信息")
        report.append(f"- 原始特征数量: {len(self.feature_names)}")
        report.append(f"- 选中特征数量: {len(self.selected_features)}")
        report.append(f"- 重要性阈值: {self.importance_threshold}")
        report.append(f"- 随机森林最大深度: {self.max_depth}")
        report.append(f"- 渠道数量: {self.channel_df.shape[1]}")
        report.append("")

        # 选中特征列表
        report.append("## 2. 选中的特征")
        report.append("按照综合重要性降序排列:")
        for i, feature in enumerate(self.selected_features, 1):
            importance = self.feature_importance[
                self.feature_importance['feature'] == feature
            ]['importance'].iloc[0]
            report.append(f"{i:2d}. {feature} (重要性: {importance:.4f})")
        report.append("")

        # 特征组分析
        report.append("## 3. 特征组分析")
        group_analysis = self.analyze_feature_groups()
        for _, row in group_analysis.iterrows():
            report.append(f"- {row['特征组']}: {row['选中原始特征数量']}/{row['总原始特征数量']} "
                        f"({row['选中比例']:.1%}), 综合重要性: {row['综合重要性']:.4f}")
        report.append("")

        # 渠道分析
        report.append("## 4. 渠道分析")
        report.append("各渠道模型准确率:")
        for channel, importance in self.channel_importance.items():
            # 计算该渠道的平均准确率（这里简化为显示处理情况）
            report.append(f"- {channel}: 已分析")
        report.append("")

        # 方法说明
        report.append("## 5. 研究方法说明")
        report.append("本研究采用嵌入法结合随机森林模型进行特征筛选，具体方法如下：")
        report.append("1. 对原始数据进行预处理，处理缺失值和分类变量编码")
        report.append("2. 按8:2比例划分训练集和测试集")
        report.append("3. 使用随机森林模型（最大深度=8）对每个渠道进行建模")
        report.append("4. 利用Gini指数计算各特征在决策树分裂点的重要性")
        report.append("5. 计算所有渠道的综合特征重要性")
        report.append(f"6. 保留综合重要性得分 > {self.importance_threshold} 的特征")
        report.append("")

        # 保存报告
        report_text = "\n".join(report)

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"特征选择报告已保存到: {save_path}")

        print(report_text)
        return report_text

    def plot_feature_importance(self, save_path=None):
        """
        绘制特征重要性图

        Args:
            save_path: 保存路径
        """
        print("\n=== 绘制特征重要性图 ===")

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('鲜食葡萄购买渠道选择影响因素分析', fontsize=16, fontweight='bold')

        # 1. 综合特征重要性（显示所有特征）
        feature_importance = self.feature_importance
        # 显示所有特征，如果太多则显示前30个
        display_features = feature_importance.head(30) if len(feature_importance) > 30 else feature_importance

        axes[0, 0].barh(range(len(display_features)), display_features['importance'],
                       color='skyblue', alpha=0.8)
        axes[0, 0].set_yticks(range(len(display_features)))
        axes[0, 0].set_yticklabels(display_features['feature'], fontsize=8)
        axes[0, 0].set_title(f'综合特征重要性 (前{len(display_features)}个)', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('重要性得分', fontsize=12)
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 特征重要性分布
        axes[0, 1].hist(feature_importance['importance'], bins=20,
                       color='lightgreen', alpha=0.7, edgecolor='black')
        axes[0, 1].axvline(self.importance_threshold, color='red', linestyle='--',
                          linewidth=2, label=f'阈值: {self.importance_threshold}')
        axes[0, 1].set_title('特征重要性分布', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('重要性得分', fontsize=12)
        axes[0, 1].set_ylabel('频数', fontsize=12)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 特征组重要性对比
        group_analysis = self.analyze_feature_groups()

        axes[1, 0].bar(range(len(group_analysis)), group_analysis['综合重要性'],
                      color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
        axes[1, 0].set_xticks(range(len(group_analysis)))
        axes[1, 0].set_xticklabels(group_analysis['特征组'], fontsize=12, rotation=45)
        axes[1, 0].set_title('特征组重要性分析', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('综合重要性', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3)

        # 4. 特征组选中比例
        axes[1, 1].pie(group_analysis['选中比例'], labels=group_analysis['特征组'],
                      autopct='%1.1f%%', startangle=90,
                      colors=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1, 1].set_title('特征组选中比例', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征重要性图已保存到: {save_path}")

        plt.show()

        return fig

    def plot_all_feature_importance(self, save_path=None):
        """
        绘制所有原始特征重要性图
        
        Args:
            save_path: 保存路径
        """
        print("\n=== 绘制所有原始特征重要性图 ===")

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        # 获取原始特征重要性数据
        original_features = list(self.original_feature_importance.keys())
        original_importance = list(self.original_feature_importance.values())
        
        # 按重要性排序
        sorted_data = sorted(zip(original_features, original_importance), 
                           key=lambda x: x[1], reverse=True)
        sorted_features, sorted_importance = zip(*sorted_data)

        # 创建大图显示所有原始特征
        fig, ax = plt.subplots(1, 1, figsize=(15, max(20, len(sorted_features) * 0.3)))
        fig.suptitle('所有原始特征重要性排序', fontsize=16, fontweight='bold')

        # 绘制所有原始特征重要性
        y_pos = range(len(sorted_features))
        bars = ax.barh(y_pos, sorted_importance, color='skyblue', alpha=0.8)
        
        # 标记选中特征
        for i, feature in enumerate(sorted_features):
            if feature in self.selected_original_features:
                bars[i].set_color('red')
                bars[i].set_alpha(0.9)

        # 设置标签
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_features, fontsize=8)
        ax.set_xlabel('重要性得分', fontsize=12)
        ax.set_title(f'所有原始特征重要性 (共{len(sorted_features)}个特征，选中{len(self.selected_original_features)}个)', 
                    fontsize=14, fontweight='bold')
        
        # 添加阈值线
        ax.axvline(self.importance_threshold, color='red', linestyle='--', 
                  linewidth=2, label=f'阈值: {self.importance_threshold}')
        
        # 添加图例
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 调整布局
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"所有原始特征重要性图已保存到: {save_path}")

        plt.show()

        return fig

    def get_selected_data(self):
        """
        获取筛选后的特征数据

        Returns:
            X_selected: 筛选后的特征矩阵
            selected_feature_names: 筛选后的特征名称
        """
        if not self.selected_features:
            print("请先进行特征选择!")
            return None, None

        # 获取选中特征的索引
        selected_indices = [self.feature_names.index(f) for f in self.selected_features
                          if f in self.feature_names]
        X_selected = self.encoded_df.iloc[:, selected_indices].values
        selected_feature_names = [self.feature_names[i] for i in selected_indices]

        print(f"获取筛选后数据: {X_selected.shape}")

        return X_selected, selected_feature_names

if __name__ == "__main__":
    # 测试特征选择
    selector = ChannelFeatureSelector()

    if selector.load_data():
        selector.preprocess_data()
        selector.encode_features()

        results = selector.select_features()
        selector.generate_report()
        selector.plot_feature_importance()

        # 获取筛选后的数据
        X_selected, feature_names = selector.get_selected_data()
        print(f"\n筛选后数据形状: {X_selected.shape}")
        print(f"筛选后特征: {feature_names}")
