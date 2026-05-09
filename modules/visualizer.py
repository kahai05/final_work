import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class Visualizer:
    def __init__(self, df, output_dir="outputs"):
        self.df = df
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def plot_time_patterns(self):
        """分析1：出行需求时间规律"""
        print("正在绘制出行需求时间规律...")
        
        # 分小时平均订单量
        hourly_counts = self.df.groupby('pickup_hour').size()
        
        # 分工作日/周末的小时分布
        weekday_hourly = self.df[self.df['is_weekend'] == 0].groupby('pickup_hour').size()
        weekend_hourly = self.df[self.df['is_weekend'] == 1].groupby('pickup_hour').size()
        
        plt.figure(figsize=(14, 8))
        
        # 子图1：总体小时分布
        plt.subplot(2, 1, 1)
        hourly_counts.plot(kind='line', marker='o', linewidth=2, color='#1f77b4')
        plt.title('纽约市出租车每小时平均订单量分布', fontsize=14)
        plt.xlabel('小时', fontsize=12)
        plt.ylabel('订单数量', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(range(0, 24))
        
        # 子图2：工作日vs周末对比
        plt.subplot(2, 1, 2)
        weekday_hourly.plot(kind='line', marker='o', label='工作日', linewidth=2)
        weekend_hourly.plot(kind='line', marker='s', label='周末', linewidth=2)
        plt.title('工作日与周末出行需求对比', fontsize=14)
        plt.xlabel('小时', fontsize=12)
        plt.ylabel('订单数量', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(range(0, 24))
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/1_time_patterns.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_zone_heatmap(self):
        """分析2：区域热度分析"""
        print("正在绘制区域热度分析...")
        
        # 上下客量TOP10区域
        top_pu_zones = self.df['PU_Zone'].value_counts().head(10)
        top_do_zones = self.df['DO_Zone'].value_counts().head(10)
        
        plt.figure(figsize=(16, 10))
        
        # 子图1：上客量TOP10
        plt.subplot(2, 2, 1)
        top_pu_zones.plot(kind='bar', color='#ff7f0e')
        plt.title('上客量最高的TOP10区域', fontsize=12)
        plt.xlabel('区域名称', fontsize=10)
        plt.ylabel('订单数量', fontsize=10)
        plt.xticks(rotation=45, ha='right')
        
        # 子图2：下客量TOP10
        plt.subplot(2, 2, 2)
        top_do_zones.plot(kind='bar', color='#2ca02c')
        plt.title('下客量最高的TOP10区域', fontsize=12)
        plt.xlabel('区域名称', fontsize=10)
        plt.ylabel('订单数量', fontsize=10)
        plt.xticks(rotation=45, ha='right')
        
        # 子图3：曼哈顿区域高峰时段热力图
        manhattan_df = self.df[self.df['PU_Borough'] == 'Manhattan']
        hourly_zone = manhattan_df.groupby(['pickup_hour', 'PU_Zone']).size().unstack(fill_value=0)
        top_manhattan_zones = hourly_zone.sum().nlargest(15).index
        hourly_zone_top = hourly_zone[top_manhattan_zones]
        
        plt.subplot(2, 1, 2)
        sns.heatmap(hourly_zone_top.T, cmap='YlOrRd', annot=False, fmt='d')
        plt.title('曼哈顿热门区域小时订单量热力图', fontsize=14)
        plt.xlabel('小时', fontsize=12)
        plt.ylabel('区域名称', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/2_zone_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_fare_factors(self):
        """分析3：车费影响因素分析"""
        print("正在绘制车费影响因素分析...")
        
        # 随机采样10000个点用于散点图，避免过密
        sample_df = self.df.sample(n=10000, random_state=42)
        
        plt.figure(figsize=(16, 12))
        
        # 子图1：行程距离 vs 车费
        plt.subplot(2, 2, 1)
        plt.scatter(sample_df['trip_distance'], sample_df['fare_amount'], 
                   alpha=0.5, s=10, color='#1f77b4')
        plt.xlabel('行程距离 (英里)', fontsize=12)
        plt.ylabel('车费金额 (美元)', fontsize=12)
        plt.title('行程距离与车费的关系', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # 子图2：时段 vs 平均车费
        hourly_fare = self.df.groupby('pickup_hour')['fare_amount'].mean()
        plt.subplot(2, 2, 2)
        hourly_fare.plot(kind='bar', color='#ff7f0e')
        plt.xlabel('小时', fontsize=12)
        plt.ylabel('平均车费 (美元)', fontsize=12)
        plt.title('不同时段的平均车费', fontsize=14)
        plt.xticks(rotation=0)
        
        # 子图3：乘客人数 vs 平均车费
        passenger_fare = self.df.groupby('passenger_count')['fare_amount'].mean()
        plt.subplot(2, 2, 3)
        passenger_fare.plot(kind='bar', color='#2ca02c')
        plt.xlabel('乘客人数', fontsize=12)
        plt.ylabel('平均车费 (美元)', fontsize=12)
        plt.title('乘客人数与平均车费的关系', fontsize=14)
        plt.xticks(rotation=0)
        
        # 子图4：是否高峰 vs 车费分布
        plt.subplot(2, 2, 4)
        rush_data = [self.df[self.df['is_rush_hour'] == 1]['fare_amount'],
                    self.df[self.df['is_rush_hour'] == 0]['fare_amount']]
        plt.boxplot(rush_data, labels=['高峰时段', '非高峰时段'], showfliers=False)
        plt.ylabel('车费金额 (美元)', fontsize=12)
        plt.title('高峰与非高峰时段车费分布对比', fontsize=14)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/3_fare_factors.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_speed_analysis(self):
        """分析4：自选分析 - 不同区域和时段的平均速度分析"""
        print("正在绘制平均速度分析...")
        
        plt.figure(figsize=(16, 10))
        
        # 子图1：不同行政区的平均速度
        borough_speed = self.df.groupby('PU_Borough')['average_speed'].mean().sort_values(ascending=False)
        plt.subplot(2, 2, 1)
        borough_speed.plot(kind='bar', color='#9467bd')
        plt.xlabel('行政区', fontsize=12)
        plt.ylabel('平均速度 (英里/小时)', fontsize=12)
        plt.title('不同行政区的平均行驶速度', fontsize=14)
        plt.xticks(rotation=45)
        
        # 子图2：不同时段的平均速度
        hourly_speed = self.df.groupby('pickup_hour')['average_speed'].mean()
        plt.subplot(2, 2, 2)
        hourly_speed.plot(kind='line', marker='o', linewidth=2, color='#8c564b')
        plt.xlabel('小时', fontsize=12)
        plt.ylabel('平均速度 (英里/小时)', fontsize=12)
        plt.title('不同时段的平均行驶速度', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.xticks(range(0, 24))
        
        # 子图3：工作日vs周末速度对比
        weekday_speed = self.df[self.df['is_weekend'] == 0].groupby('pickup_hour')['average_speed'].mean()
        weekend_speed = self.df[self.df['is_weekend'] == 1].groupby('pickup_hour')['average_speed'].mean()
        
        plt.subplot(2, 1, 2)
        weekday_speed.plot(kind='line', marker='o', label='工作日', linewidth=2)
        weekend_speed.plot(kind='line', marker='s', label='周末', linewidth=2)
        plt.xlabel('小时', fontsize=12)
        plt.ylabel('平均速度 (英里/小时)', fontsize=12)
        plt.title('工作日与周末平均速度对比', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(range(0, 24))
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/4_speed_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def generate_all_plots(self):
        """生成所有分析图表"""
        self.plot_time_patterns()
        self.plot_zone_heatmap()
        self.plot_fare_factors()
        self.plot_speed_analysis()
        print("所有分析图表已生成并保存至 outputs/ 目录")