import re
import pandas as pd
import os

class QASystem:
    def __init__(self, df, predictor, zone_df):
        self.df = df
        self.predictor = predictor
        self.zone_df = zone_df
        self.zone_name_to_id = dict(zip(zone_df['Zone'].str.lower(), zone_df['LocationID']))
        self.borough_name_to_id = dict(zip(zone_df['Borough'].str.lower(), zone_df['LocationID']))
        
        # 定义问题类型和对应的正则表达式
        self.patterns = {
            'hourly_demand': [
                r'(几点|哪个小时|什么时间).*(最多|最少|高峰|低谷)',
                r'(早上|上午|下午|晚上|凌晨).*(订单|需求|出行)',
                r'(\d+)点.*(订单|需求|出行)'
            ],
            'zone_ranking': [
                r'(哪个|哪些).*(区域|地区|地方).*(最多|最少|热门|冷清)',
                r'(上客|下客|订单).*(top|前|排名).*(\d+)',
                r'(曼哈顿|布鲁克林|皇后区|布朗克斯|斯塔滕岛).*(订单|需求)'
            ],
            'demand_prediction': [
                r'(预测|预计|估计).*(\d+)点.*(需求|订单|出行)',
                r'(明天|今天).*(\d+)点.*(多少|几个)订单',
                r'(哪个|什么).*区域.*(需求|订单).*高'
            ],
            'fare_estimation': [
                r'(多少钱|费用|价格|车费).*(\d+).*(英里|公里)',
                r'(从|到).*到.*(多少钱|费用)',
                r'(平均|大概).*车费'
            ],
            'speed_info': [
                r'(速度|快慢|堵车).*(几点|哪个小时|什么时间)',
                r'(哪个|什么).*(区域|地区).*(快|慢|堵车)',
                r'(工作日|周末).*(速度|堵车)'
            ]
        }
        
    def extract_hour(self, question):
        """从问题中提取小时"""
        hour_match = re.search(r'(\d+)点', question)
        if hour_match:
            return int(hour_match.group(1))
        
        time_map = {
            '早上': 8, '上午': 10, '中午': 12, '下午': 15,
            '晚上': 19, '凌晨': 3, '深夜': 23
        }
        for time_str, hour in time_map.items():
            if time_str in question:
                return hour
        
        return None
    
    def extract_zone(self, question):
        """从问题中提取区域名称"""
        question_lower = question.lower()
        
        # 先匹配完整区域名称
        for zone_name, zone_id in self.zone_name_to_id.items():
            if zone_name in question_lower:
                return zone_id, zone_name
        
        # 再匹配行政区
        borough_map = {
            '曼哈顿': 'Manhattan', '布鲁克林': 'Brooklyn', 
            '皇后区': 'Queens', '布朗克斯': 'Bronx',
            '斯塔滕岛': 'Staten Island'
        }
        for cn_name, en_name in borough_map.items():
            if cn_name in question:
                return None, en_name
        
        return None, None
    
    def extract_distance(self, question):
        """从问题中提取距离"""
        distance_match = re.search(r'(\d+).*(英里|公里)', question)
        if distance_match:
            distance = float(distance_match.group(1))
            unit = distance_match.group(2)
            if unit == '公里':
                distance = distance * 0.621371  # 转换为英里
            return distance
        return None
    
    def answer_hourly_demand(self, question):
        """回答关于时段需求的问题"""
        hour = self.extract_hour(question)
        
        if '最多' in question or '高峰' in question:
            peak_hour = self.df.groupby('pickup_hour').size().idxmax()
            peak_count = self.df.groupby('pickup_hour').size().max()
            return f"出行需求最高的时段是{peak_hour}点，该时段共有{peak_count:,}单订单。\n图表路径: outputs/1_time_patterns.png"
        
        elif '最少' in question or '低谷' in question:
            low_hour = self.df.groupby('pickup_hour').size().idxmin()
            low_count = self.df.groupby('pickup_hour').size().min()
            return f"出行需求最低的时段是{low_hour}点，该时段共有{low_count:,}单订单。\n图表路径: outputs/1_time_patterns.png"
        
        elif hour is not None:
            hour_count = self.df[self.df['pickup_hour'] == hour].shape[0]
            return f"{hour}点共有{hour_count:,}单订单。\n图表路径: outputs/1_time_patterns.png"
        
        else:
            avg_hourly = self.df.groupby('pickup_hour').size().mean()
            return f"平均每小时有{avg_hourly:,.0f}单订单。早高峰7-9点和晚高峰17-19点是出行高峰期。\n图表路径: outputs/1_time_patterns.png"
    
    def answer_zone_ranking(self, question):
        """回答关于区域排名的问题"""
        top_n_match = re.search(r'(top|前|排名).*(\d+)', question.lower())
        top_n = int(top_n_match.group(2)) if top_n_match else 10
        
        zone_id, zone_name = self.extract_zone(question)
        
        if '下客' in question:
            top_zones = self.df['DO_Zone'].value_counts().head(top_n)
            type_str = '下客'
        else:
            top_zones = self.df['PU_Zone'].value_counts().head(top_n)
            type_str = '上客'
        
        if zone_name and zone_name in ['Manhattan', 'Brooklyn', 'Queens', 'Bronx', 'Staten Island']:
            borough_df = self.df[self.df['PU_Borough'] == zone_name]
            borough_count = len(borough_df)
            top_borough_zones = borough_df['PU_Zone'].value_counts().head(5)
            result = f"{zone_name}共有{borough_count:,}单订单。\n该行政区内最热门的5个区域是:\n"
            for i, (zone, count) in enumerate(top_borough_zones.items(), 1):
                result += f"{i}. {zone}: {count:,}单\n"
            result += "\n图表路径: outputs/2_zone_heatmap.png"
            return result
        
        result = f"{type_str}量最高的TOP{top_n}区域是:\n"
        for i, (zone, count) in enumerate(top_zones.items(), 1):
            result += f"{i}. {zone}: {count:,}单\n"
        result += "\n图表路径: outputs/2_zone_heatmap.png"
        return result
    
    def answer_demand_prediction(self, question):
        """回答关于需求预测的问题"""
        hour = self.extract_hour(question)
        zone_id, zone_name = self.extract_zone(question)
        
        if hour is None:
            hour = 18  # 默认预测晚高峰
        
        if zone_id is None:
            # 默认预测曼哈顿中城
            zone_id = 161  # Midtown Center
            zone_name = 'Midtown Center'
        
        # 默认预测周一
        day_of_week = 0
        
        predicted_demand = self.predictor.predict_demand(zone_id, hour, day_of_week)
        
        return f"预测{zone_name}区域在周{day_of_week+1}的{hour}点出行需求量约为{predicted_demand}单。\n模型对比图表: outputs/model_comparison.png"
    
    def answer_fare_estimation(self, question):
        """回答关于车费估算的问题"""
        distance = self.extract_distance(question)
        
        if distance is None:
            avg_fare = self.df['fare_amount'].mean()
            avg_distance = self.df['trip_distance'].mean()
            fare_per_mile = self.df['fare_per_mile'].mean()
            return f"平均车费为${avg_fare:.2f}，平均行程距离为{avg_distance:.2f}英里，平均每英里费用为${fare_per_mile:.2f}。\n图表路径: outputs/3_fare_factors.png"
        else:
            # 基于线性回归估算车费
            avg_fare_per_mile = self.df['fare_per_mile'].mean()
            base_fare = 2.5  # 纽约出租车起步价
            estimated_fare = base_fare + distance * avg_fare_per_mile
            return f"估算{distance:.2f}英里的行程车费约为${estimated_fare:.2f}。\n图表路径: outputs/3_fare_factors.png"
    
    def answer_speed_info(self, question):
        """回答关于速度和堵车的问题"""
        hour = self.extract_hour(question)
        
        if '最快' in question or '不堵车' in question:
            fast_hour = self.df.groupby('pickup_hour')['average_speed'].mean().idxmax()
            fast_speed = self.df.groupby('pickup_hour')['average_speed'].mean().max()
            return f"行驶速度最快的时段是{fast_hour}点，平均速度为{fast_speed:.2f}英里/小时，此时段交通最顺畅。\n图表路径: outputs/4_speed_analysis.png"
        
        elif '最慢' in question or '最堵车' in question:
            slow_hour = self.df.groupby('pickup_hour')['average_speed'].mean().idxmin()
            slow_speed = self.df.groupby('pickup_hour')['average_speed'].mean().min()
            return f"行驶速度最慢的时段是{slow_hour}点，平均速度为{slow_speed:.2f}英里/小时，此时段交通最拥堵。\n图表路径: outputs/4_speed_analysis.png"
        
        elif hour is not None:
            hour_speed = self.df[self.df['pickup_hour'] == hour]['average_speed'].mean()
            return f"{hour}点的平均行驶速度为{hour_speed:.2f}英里/小时。\n图表路径: outputs/4_speed_analysis.png"
        
        else:
            avg_speed = self.df['average_speed'].mean()
            return f"整体平均行驶速度为{avg_speed:.2f}英里/小时。工作日早晚高峰时段速度明显下降。\n图表路径: outputs/4_speed_analysis.png"
    
    def answer_question(self, question):
        """主问答函数"""
        question = question.strip()
        
        # 匹配问题类型
        for q_type, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, question, re.IGNORECASE):
                    if q_type == 'hourly_demand':
                        return self.answer_hourly_demand(question)
                    elif q_type == 'zone_ranking':
                        return self.answer_zone_ranking(question)
                    elif q_type == 'demand_prediction':
                        return self.answer_demand_prediction(question)
                    elif q_type == 'fare_estimation':
                        return self.answer_fare_estimation(question)
                    elif q_type == 'speed_info':
                        return self.answer_speed_info(question)
        
        # 无法匹配的问题
        return "抱歉，我无法理解您的问题。我可以回答以下类型的问题：\n" \
               "1. 时段需求查询（如：几点订单最多？）\n" \
               "2. 区域排名查询（如：哪个区域最热门？）\n" \
               "3. 需求预测（如：预测18点的订单量）\n" \
               "4. 车费估算（如：5英里多少钱？）\n" \
               "5. 速度信息（如：什么时候最堵车？）"
    
    def run_interactive(self):
        """运行交互式问答循环"""
        print("\n" + "="*50)
        print("纽约市出租车出行数据智能问答系统")
        print("="*50)
        print("输入 'exit' 或 'quit' 退出系统")
        print("支持的问题类型：时段需求、区域排名、需求预测、车费估算、速度信息")
        print("="*50 + "\n")
        
        while True:
            user_input = input("请输入您的问题: ")
            if user_input.lower() in ['exit', 'quit', '退出']:
                print("感谢使用，再见！")
                break
            
            answer = self.answer_question(user_input)
            print("\n回答:")
            print(answer)
            print("-"*50 + "\n")