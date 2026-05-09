import pandas as pd
import numpy as np
from datetime import datetime
import os

class DataProcessor:
    def __init__(self, data_path="data/yellow_tripdata_2023-01.parquet", 
                 zone_path="data/taxi_zone_lookup.csv"):
        self.data_path = data_path
        self.zone_path = zone_path
        self.df = None
        self.zone_df = None
        
    def load_data(self):
        """加载原始数据和区域映射表"""
        print("正在加载数据...")
        self.df = pd.read_parquet(self.data_path)
        self.zone_df = pd.read_csv(self.zone_path)
        print(f"数据加载完成，共 {len(self.df)} 条记录")
        return self
    
    def generate_quality_report(self, output_path="outputs/data_quality_report.txt"):
        """生成数据质量报告"""
        print("正在生成数据质量报告...")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*50 + "\n")
            f.write("纽约市出租车数据质量报告\n")
            f.write("="*50 + "\n\n")
            
            # 基本信息
            f.write(f"数据总行数: {len(self.df)}\n")
            f.write(f"数据总列数: {len(self.df.columns)}\n")
            f.write(f"内存占用: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
            
            # 缺失值统计
            f.write("缺失值统计:\n")
            missing = self.df.isnull().sum()
            missing_rate = (missing / len(self.df)) * 100
            for col, miss, rate in zip(missing.index, missing.values, missing_rate.values):
                if miss > 0:
                    f.write(f"  {col}: {miss} ({rate:.2f}%)\n")
            f.write("\n")
            
            # 异常值统计
            f.write("异常值统计:\n")
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                q1 = self.df[col].quantile(0.25)
                q3 = self.df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers = ((self.df[col] < lower) | (self.df[col] > upper)).sum()
                outlier_rate = (outliers / len(self.df)) * 100
                if outlier_rate > 0.1:
                    f.write(f"  {col}: {outliers} ({outlier_rate:.2f}%)\n")
        
        print(f"数据质量报告已保存至 {output_path}")
        return self
    
    def clean_data(self):
        """清洗数据并说明每步策略"""
        print("正在清洗数据...")
        df = self.df.copy()
        
        # 1. 过滤时间范围：只保留2023年1月的数据
        df = df[(df['tpep_pickup_datetime'] >= '2023-01-01') & 
                (df['tpep_pickup_datetime'] < '2023-02-01')]
        
        # 2. 过滤异常行程距离：距离>0且<100英里
        df = df[(df['trip_distance'] > 0) & (df['trip_distance'] < 100)]
        
        # 3. 过滤异常车费：总金额>0且<500美元
        df = df[(df['total_amount'] > 0) & (df['total_amount'] < 500)]
        
        # 4. 过滤异常乘客人数：1-6人
        df = df[(df['passenger_count'] >= 1) & (df['passenger_count'] <= 6)]
        
        # 5. 过滤无效上下车区域
        df = df[(df['PULocationID'] >= 1) & (df['PULocationID'] <= 263)]
        df = df[(df['DOLocationID'] >= 1) & (df['DOLocationID'] <= 263)]
        
        # 6. 删除缺失值
        df = df.dropna(subset=['passenger_count', 'trip_distance', 'total_amount'])
        
        print(f"数据清洗完成，剩余 {len(df)} 条记录")
        self.df = df
        return self
    
    def extract_features(self):
        """提取时间特征和衍生特征"""
        print("正在提取特征...")
        df = self.df.copy()
        
        # 基础时间特征
        df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
        df['pickup_day'] = df['tpep_pickup_datetime'].dt.day
        df['pickup_weekday'] = df['tpep_pickup_datetime'].dt.weekday  # 0=周一, 6=周日
        df['is_weekend'] = df['pickup_weekday'].isin([5, 6]).astype(int)
        
        # 高峰时段：早高峰7-9点，晚高峰17-19点
        df['is_rush_hour'] = ((df['pickup_hour'] >= 7) & (df['pickup_hour'] <= 9) | 
                              (df['pickup_hour'] >= 17) & (df['pickup_hour'] <= 19)).astype(int)
        
        # 衍生特征1：行程时长（分钟）
        df['trip_duration'] = (df['tpep_dropoff_datetime'] - 
                              df['tpep_pickup_datetime']).dt.total_seconds() / 60
        # 过滤异常时长：1-180分钟
        df = df[(df['trip_duration'] > 1) & (df['trip_duration'] < 180)]
        
        # 衍生特征2：平均速度（英里/小时）
        df['average_speed'] = df['trip_distance'] / (df['trip_duration'] / 60)
        # 过滤异常速度：0-80 mph
        df = df[(df['average_speed'] > 0) & (df['average_speed'] < 80)]
        
        # 衍生特征3：单位距离费用（美元/英里）
        df['fare_per_mile'] = df['fare_amount'] / df['trip_distance']
        
        # 合并区域名称
        df = df.merge(self.zone_df[['LocationID', 'Borough', 'Zone']], 
                     left_on='PULocationID', right_on='LocationID', how='left')
        df = df.rename(columns={'Borough': 'PU_Borough', 'Zone': 'PU_Zone'})
        df = df.drop('LocationID', axis=1)
        
        df = df.merge(self.zone_df[['LocationID', 'Borough', 'Zone']], 
                     left_on='DOLocationID', right_on='LocationID', how='left')
        df = df.rename(columns={'Borough': 'DO_Borough', 'Zone': 'DO_Zone'})
        df = df.drop('LocationID', axis=1)
        
        self.df = df
        print(f"特征提取完成，最终数据集大小: {len(df)} 条记录")
        return self
    
    def get_processed_data(self):
        """返回处理后的数据"""
        return self.df
    
    def save_processed_data(self, output_path="data/processed_data.parquet"):
        """保存处理后的数据"""
        self.df.to_parquet(output_path, index=False)
        print(f"处理后的数据已保存至 {output_path}")
        return self