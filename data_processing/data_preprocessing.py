"""
数据预处理模块
处理葡萄消费者特征数据，包括无序分类变量、有序分类变量和缺失值处理
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='most_frequent')
        self.feature_names = []
        # 初始化变量类型
        self.identify_variable_types()
        
    def load_data(self, select_file='select.xlsx', channel_file='channel.xlsx'):
        """加载数据文件"""
        try:
            self.select_df = pd.read_excel(select_file)
            self.channel_df = pd.read_excel(channel_file)
            print(f"成功加载数据: select.xlsx {self.select_df.shape}, channel.xlsx {self.channel_df.shape}")
            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False
    
    def identify_variable_types(self):
        """识别变量类型"""
        # 无序分类变量（包括渠道数据）
        self.nominal_vars = [
            '性别', '文化水平', '职业', '婚姻状况', '户口属性', 
            '常居地', '穗重', '紧密度', 
            '香型', '香气强度', '肉质', '葡萄口味', '有无籽', '果粉', '剥皮难易度',
            # 渠道数据也是分类型数据（0/1编码）
            '流动商贩/水果摊', '农贸市场/菜市场', '水果专卖店/小超市', '大型超市', 
            '水果批发市场', '葡萄园采摘', '淘宝/京东等综合电商平台', '拼多多等拼单电商平台', 
            '"每日优鲜"等生鲜电商平台', '小红书/今日头条等分享平台', '抖音/快手等直播短视频平台', 
            '微信朋友圈等社交平台', '社区/社群团购', '大型超市的线上下单外送平台'
        ]
        
        # 有序分类变量（重要性评分和有序特征）
        self.ordinal_vars = [
            '年龄',  # 年龄是有序的：18-25, 26-35, 36-45, 46-55, 55+
            '年食用量',  # 年食用量是有序的：10斤以下, 10-20斤, 20-30斤, 30-40斤, 40斤以上
            '家庭人口数',  # 家庭人口数是有序的：1, 2, 3, 4, 5, 6+
            '人均月收入',  # 人均月收入是有序的：2000以下, 2000-3000, 3001-5000, 5001-7000, 7001-10000, 10001-15000, 15000-20000, 20000以上
            '价位',  # 价位是有序的：<5, 5.1-8, 8.1-10, 10.1-15, 15.1-20, 20.1-30, >30
            '果粒大小重要性', '果粒形状', '色泽重要性', '香型重要性', 
            '香气强度重要性', '肉质重要性', '酸甜度重要性', '有无籽重要性', 
            '果粉重要性', '剥皮容易程度重要性', '价格重要性', '新鲜度重要性', 
            '包装重要性', '品质重要性', '品种重要性', '销售环境重要性', 
            '有无公害重要性', '品牌重要性', '产地重要性', '可追溯性重要性'
        ]
        
        # 数值型变量（真正的数值型数据）
        # 根据用户反馈，这些变量都是有序分类的，不是真正的数值型
        self.numerical_vars = []
        
        # 多选题变量（01编码）
        self.multiple_choice_vars = [
            '小果粒', '中果粒', '大果粒', '特大果粒',
            '球型或近球型', '椭球型', '长指型', '圆柱型',
            '黄白色', '绿色', '黄绿色', '粉红色', '红色', '紫红色', '紫黑色',
            # 渠道数据也是多选题（0/1编码）
            '流动商贩/水果摊', '农贸市场/菜市场', '水果专卖店/小超市', '大型超市', 
            '水果批发市场', '葡萄园采摘', '淘宝/京东等综合电商平台', '拼多多等拼单电商平台', 
            '"每日优鲜"等生鲜电商平台', '小红书/今日头条等分享平台', '抖音/快手等直播短视频平台', 
            '微信朋友圈等社交平台', '社区/社群团购', '大型超市的线上下单外送平台'
        ]
        
        print(f"无序分类变量: {len(self.nominal_vars)}个")
        print(f"有序分类变量: {len(self.ordinal_vars)}个")
        print(f"数值型变量: {len(self.numerical_vars)}个")
        print(f"多选题变量: {len(self.multiple_choice_vars)}个")
        
    def handle_missing_values(self, df, missing_value=-3):
        """处理缺失值"""
        print(f"处理缺失值，-3表示未填写...")
        
        # 统计缺失值
        missing_counts = (df == missing_value).sum()
        print(f"缺失值统计:")
        for col, count in missing_counts.items():
            if count > 0:
                print(f"  {col}: {count}个缺失值 ({count/len(df)*100:.1f}%)")
        
        # 用-3替换缺失值，后续用众数填充
        df = df.replace(missing_value, np.nan)
        
        # 对分类变量用众数填充
        categorical_cols = self.nominal_vars + self.ordinal_vars
        for col in categorical_cols:
            if col in df.columns:
                mode_value = df[col].mode()
                if len(mode_value) > 0:
                    df[col] = df[col].fillna(mode_value[0])
                else:
                    df[col] = df[col].fillna(df[col].median())
        
        # 对多选题变量用0填充（表示未选择）
        for col in self.multiple_choice_vars:
            if col in df.columns:
                df[col] = df[col].fillna(0)
        
        return df
    
    def encode_nominal_variables(self, df):
        """编码无序分类变量 - 使用独热编码"""
        print("编码无序分类变量...")
        encoded_df = df.copy()
        
        for col in self.nominal_vars:
            if col in df.columns:
                # 检查数据是否已经是数值型
                if pd.api.types.is_numeric_dtype(df[col]):
                    print(f"  {col}: 已经是数值型，使用独热编码")
                    # 对数值型数据进行独热编码
                    dummies = pd.get_dummies(df[col], prefix=col)
                    # 删除原列，添加独热编码列
                    encoded_df = encoded_df.drop(col, axis=1)
                    encoded_df = pd.concat([encoded_df, dummies], axis=1)
                    print(f"    {col}: {len(dummies.columns)}个独热编码列")
                else:
                    # 对文本型数据使用独热编码
                    dummies = pd.get_dummies(df[col], prefix=col)
                    # 删除原列，添加独热编码列
                    encoded_df = encoded_df.drop(col, axis=1)
                    encoded_df = pd.concat([encoded_df, dummies], axis=1)
                    print(f"    {col}: {len(dummies.columns)}个独热编码列")
        
        return encoded_df
    
    def encode_ordinal_variables(self, df):
        """处理有序分类变量（重要性评分）- 使用序数编码"""
        print("处理有序分类变量（序数编码）...")
        encoded_df = df.copy()
        
        for col in self.ordinal_vars:
            if col in df.columns:
                # 检查数据是否已经是数值型
                if pd.api.types.is_numeric_dtype(df[col]):
                    # 对于1-5评分，保持序数性质，不进行标准化
                    print(f"  {col}: 序数编码，范围 {df[col].min()}-{df[col].max()}")
                    # 用中位数填充缺失值
                    encoded_df[col] = df[col].fillna(df[col].median())
                else:
                    # 对于非数值型的有序分类变量，尝试转换为数值型
                    # 如果原始数据已经是数值型（如1、2、3、4、5），直接转换
                    encoded_df[col] = pd.to_numeric(df[col], errors='coerce')
                    
                    # 检查转换后是否有有效数据
                    if encoded_df[col].notna().any():
                        # 用中位数填充缺失值
                        encoded_df[col] = encoded_df[col].fillna(encoded_df[col].median())
                        print(f"  {col}: 序数编码，范围 {encoded_df[col].min()}-{encoded_df[col].max()}")
                    else:
                        # 如果转换后全部是NaN，说明原始数据是字符串，需要手动映射
                        print(f"  {col}: 原始数据为字符串，需要手动映射")
                        # 这里可以根据实际数据内容添加映射逻辑
                        # 暂时用0填充
                        encoded_df[col] = 0
                        print(f"  {col}: 暂时用0填充，需要根据实际数据调整映射")
        
        return encoded_df
    
    def encode_numerical_variables(self, df):
        """处理数值型变量（真正的数值型数据）"""
        print("处理数值型变量...")
        encoded_df = df.copy()
        
        for col in self.numerical_vars:
            if col in df.columns:
                # 转换为数值型
                encoded_df[col] = pd.to_numeric(df[col], errors='coerce')
                # 用中位数填充缺失值
                encoded_df[col] = encoded_df[col].fillna(encoded_df[col].median())
                print(f"  {col}: 范围 {encoded_df[col].min()}-{encoded_df[col].max()}")
        
        return encoded_df
    
    def process_multiple_choice_variables(self, df):
        """处理多选题变量"""
        print("处理多选题变量...")
        processed_df = df.copy()
        
        for col in self.multiple_choice_vars:
            if col in df.columns:
                # 确保为数值型，0或1
                processed_df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                processed_df[col] = (processed_df[col] > 0).astype(int)
                print(f"  {col}: {processed_df[col].sum()}人选择")
        
        return processed_df
    
    def preprocess_features(self):
        """完整的特征预处理流程"""
        if not hasattr(self, 'select_df'):
            print("请先加载数据!")
            return None
        
        print("开始数据预处理...")
        
        # 识别变量类型
        self.identify_variable_types()
        
        # 处理缺失值
        processed_df = self.handle_missing_values(self.select_df.copy())
        
        # 编码无序分类变量
        processed_df = self.encode_nominal_variables(processed_df)
        
        # 处理数值型变量（包括有序分类型数据）
        processed_df = self.encode_numerical_variables(processed_df)
        
        # 处理有序分类变量（如果还有未处理的）
        processed_df = self.encode_ordinal_variables(processed_df)
        
        # 处理多选题变量
        processed_df = self.process_multiple_choice_variables(processed_df)
        
        # 保存特征名称
        self.feature_names = processed_df.columns.tolist()
        
        print(f"预处理完成，最终特征数: {len(self.feature_names)}")
        return processed_df
    
    def get_processed_data(self):
        """获取预处理后的数据"""
        processed_df = self.preprocess_features()
        if processed_df is not None:
            # 标准化特征
            X = self.scaler.fit_transform(processed_df)
            return X, processed_df
        return None, None
    
    def get_channel_data(self):
        """获取销售渠道数据"""
        if hasattr(self, 'channel_df'):
            return self.channel_df
        return None

if __name__ == "__main__":
    # 测试数据预处理
    preprocessor = DataPreprocessor()
    
    if preprocessor.load_data():
        X, processed_df = preprocessor.get_processed_data()
        if X is not None:
            print(f"预处理后数据形状: {X.shape}")
            print(f"特征名称: {preprocessor.feature_names[:10]}...")
            
            # 显示数据统计
            print("\n数据统计:")
            print(processed_df.describe())


