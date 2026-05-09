import os
import sys
from modules.data_processor import DataProcessor
from modules.visualizer import Visualizer
from modules.predictor import DemandPredictor
from modules.qa_system import QASystem

def main():
    print("="*60)
    print("纽约市出租车出行数据分析与智能问答系统")
    print("="*60)
    
    # 创建必要的目录
    os.makedirs('data', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    # 检查数据文件是否存在
    data_path = "data/yellow_tripdata_2023-01.parquet"
    zone_path = "data/taxi_zone_lookup.csv"
    
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在！")
        print("请先从 https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page 下载")
        print("2023年1月 Yellow Taxi Trip Records (PARQUET) 并重命名为 yellow_tripdata_2023-01.parquet")
        sys.exit(1)
    
    if not os.path.exists(zone_path):
        print(f"错误: 区域映射文件 {zone_path} 不存在！")
        print("请下载 Taxi Zone Lookup Table (CSV) 并重命名为 taxi_zone_lookup.csv")
        sys.exit(1)
    
    # M1: 数据处理
    print("\n[1/4] 正在进行数据处理...")
    processor = DataProcessor(data_path, zone_path)
    processor.load_data()
    processor.generate_quality_report()
    processor.clean_data()
    processor.extract_features()
    processor.save_processed_data()
    df = processor.get_processed_data()
    zone_df = processor.zone_df
    
    # M2: 分析可视化
    print("\n[2/4] 正在生成分析可视化图表...")
    visualizer = Visualizer(df)
    visualizer.generate_all_plots()
    
    # M3: 预测模型
    print("\n[3/4] 正在训练预测模型...")
    predictor = DemandPredictor(df)
    predictor.prepare_data()
    predictor.train_neural_network(epochs=30)
    predictor.train_random_forest()
    predictor.compare_models()
    
    # M4: 问答系统
    print("\n[4/4] 启动智能问答系统...")
    qa_system = QASystem(df, predictor, zone_df)
    qa_system.run_interactive()
    
    print("\n所有任务完成！")
    print("数据质量报告: outputs/data_quality_report.txt")
    print("分析图表: outputs/ 目录下的所有png文件")
    print("模型对比结果: outputs/model_comparison.txt")

if __name__ == "__main__":
    main()