"""
鲜食葡萄购买渠道聚类分析算法包
包含适用于渠道聚类分析的核心算法
"""

# K-Means算法包
from k_means import BasicKMeans, ModernKMeans

# K-Prototypes算法包
from k_prototypes import KPrototypes

# K-Modes算法包
from k_modes import KModes

# Gower距离层次聚类算法包
from gower_hierarchical import GowerHierarchicalClustering

# 现代聚类算法
from modern_clustering import (
    ModernHDBSCAN,
    ModernSpectralClustering,
    ModernClusteringFactory
)

# 基础接口
from base_clustering import (
    BaseClustering,
    ClusteringFactory,
    UniversalClustering,
    ClusteringComparison
)

__version__ = "1.0.0"
__author__ = "Grape Channel Clustering Analysis Team"

__all__ = [
    # K-Means算法
    'BasicKMeans',
    'ModernKMeans',
    
    # K-Prototypes算法
    'KPrototypes',
    
    # K-Modes算法
    'KModes',
    
    # Gower距离层次聚类算法
    'GowerHierarchicalClustering',
    
    # 现代算法
    'ModernHDBSCAN',
    'ModernSpectralClustering',
    'ModernClusteringFactory',
    
    # 基础接口
    'BaseClustering',
    'ClusteringFactory',
    'UniversalClustering',
    'ClusteringComparison'
]

# 包信息
PACKAGE_INFO = {
    'name': 'Grape Channel Clustering Analysis',
    'version': __version__,
    'description': '鲜食葡萄购买渠道聚类分析算法包，适用于渠道聚类分析',
    'algorithms': [
        # 基础算法
        {
            'name': 'BasicKMeans',
            'description': '基础K-Means聚类算法，适用于数值数据',
            'data_types': ['numerical'],
            'category': 'basic'
        },
        {
            'name': 'KPrototypes', 
            'description': 'K-Prototypes聚类算法，适用于混合数据类型',
            'data_types': ['mixed'],
            'category': 'basic'
        },
        {
            'name': 'KModes',
            'description': 'K-Modes聚类算法，适用于分类数据',
            'data_types': ['categorical'],
            'category': 'basic'
        },
        # 现代算法
        {
            'name': 'ModernKMeans',
            'description': '现代K-Means聚类算法，支持有序和无序离散型数据',
            'data_types': ['numerical', 'ordinal', 'categorical', 'mixed'],
            'category': 'modern'
        },
        {
            'name': 'ModernHDBSCAN',
            'description': '现代HDBSCAN密度聚类算法，支持离散型数据',
            'data_types': ['numerical', 'ordinal', 'categorical', 'mixed'],
            'category': 'modern'
        },
        {
            'name': 'ModernSpectralClustering',
            'description': '现代谱聚类算法，支持离散型数据',
            'data_types': ['numerical', 'ordinal', 'categorical', 'mixed'],
            'category': 'modern'
        }
    ],
    'features': [
        '支持有序和无序离散型数据',
        '自动数据类型检测',
        '智能算法选择',
        '统一接口设计',
        '全面的性能评估',
        '可视化功能'
    ],
    'data_types_supported': [
        'numerical',      # 数值数据
        'ordinal',        # 有序分类数据
        'categorical',    # 无序分类数据
        'mixed'          # 混合数据类型
    ]
}

def get_package_info():
    """
    获取包信息
    
    Returns:
        dict: 包信息字典
    """
    return PACKAGE_INFO

def list_algorithms():
    """
    列出所有可用的聚类算法
    
    Returns:
        list: 算法列表
    """
    return [alg['name'] for alg in PACKAGE_INFO['algorithms']]

def get_algorithm_info(algorithm_name: str):
    """
    获取特定算法的信息
    
    Args:
        algorithm_name: 算法名称
        
    Returns:
        dict: 算法信息
    """
    for alg in PACKAGE_INFO['algorithms']:
        if alg['name'] == algorithm_name:
            return alg
    return None

def quick_start():
    """
    快速开始指南
    """
    print("🍇 鲜食葡萄购买渠道聚类分析 - 快速开始指南")
    print("=" * 60)
    
    print("\n1. 导入算法:")
    print("   # 基础算法")
    print("   from clustering import BasicKMeans, KPrototypes, KModes")
    print("   # 现代算法")
    print("   from clustering import ModernKMeans, ModernHDBSCAN, ModernSpectralClustering")
    print("   # 统一接口")
    print("   from clustering import UniversalClustering, ClusteringComparison")
    
    print("\n2. 渠道聚类分析:")
    print("   # 使用筛选后的特征数据")
    print("   kmeans = BasicKMeans(n_clusters=3)")
    print("   labels = kmeans.fit_predict(filtered_features)")
    
    print("\n3. 混合数据聚类 (特征+渠道):")
    print("   # K-Prototypes适用于混合数据")
    print("   kprototypes = KPrototypes(n_clusters=3)")
    print("   labels = kprototypes.fit_predict(combined_data, numerical_features, categorical_features)")
    
    print("\n4. 现代算法 (支持离散型数据):")
    print("   # 现代K-Means支持有序和无序离散型数据")
    print("   modern_kmeans = ModernKMeans(n_clusters=3)")
    print("   labels = modern_kmeans.fit_predict(mixed_data)")
    
    print("\n5. 算法比较:")
    print("   comparison = ClusteringComparison(['kmeans', 'modern_kmeans', 'hdbscan'])")
    print("   results = comparison.compare(data)")
    print("   best_algorithm, best_metrics = comparison.get_best_algorithm()")
    
    print("\n6. 支持的数据类型:")
    print("   - numerical: 数值数据 (如年龄、收入)")
    print("   - ordinal: 有序分类数据 (如评分1-5)")
    print("   - categorical: 无序分类数据 (如性别、职业)")
    print("   - mixed: 混合数据类型 (特征+渠道)")
    
    print("\n详细文档请参考各个算法类的文档字符串。")

if __name__ == "__main__":
    quick_start()
