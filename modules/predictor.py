import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class TaxiDemandDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y.values.reshape(-1, 1))
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class DemandPredictorNN(nn.Module):
    def __init__(self, input_dim):
        super(DemandPredictorNN, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        return self.layers(x)

class DemandPredictor:
    def __init__(self, df, output_dir="outputs"):
        self.df = df
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.scaler = StandardScaler()
        
    def prepare_data(self):
        """准备预测数据：按区域和小时聚合需求"""
        print("正在准备预测数据...")
        
        # 按区域、日期、小时聚合订单量
        demand_data = self.df.groupby([
            'PULocationID', 
            self.df['tpep_pickup_datetime'].dt.date,
            'pickup_hour'
        ]).size().reset_index(name='demand')
        
        # 提取特征
        demand_data['day_of_week'] = pd.to_datetime(demand_data['tpep_pickup_datetime']).dt.weekday
        demand_data['is_weekend'] = demand_data['day_of_week'].isin([5, 6]).astype(int)
        demand_data['is_rush_hour'] = ((demand_data['pickup_hour'] >= 7) & (demand_data['pickup_hour'] <= 9) | 
                                      (demand_data['pickup_hour'] >= 17) & (demand_data['pickup_hour'] <= 19)).astype(int)
        
        # 选择特征和目标
        self.features = ['PULocationID', 'pickup_hour', 'day_of_week', 'is_weekend', 'is_rush_hour']
        self.target = 'demand'
        
        X = demand_data[self.features]
        y = demand_data[self.target]
        
        # 划分训练集和测试集 (8:2)
        train_size = int(0.8 * len(demand_data))
        self.X_train, self.X_test = X[:train_size], X[train_size:]
        self.y_train, self.y_test = y[:train_size], y[train_size:]
        
        # 标准化特征
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"训练集大小: {len(self.X_train)}, 测试集大小: {len(self.X_test)}")
        return self
    
    def train_neural_network(self, epochs=50, batch_size=64, lr=0.001):
        """训练神经网络模型"""
        print("正在训练神经网络模型...")
        
        # 创建数据加载器
        train_dataset = TaxiDemandDataset(self.X_train_scaled, self.y_train)
        test_dataset = TaxiDemandDataset(self.X_test_scaled, self.y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # 初始化模型
        input_dim = len(self.features)
        self.nn_model = DemandPredictorNN(input_dim)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.nn_model.parameters(), lr=lr)
        
        # 训练过程
        train_losses = []
        test_losses = []
        
        for epoch in range(epochs):
            self.nn_model.train()
            train_loss = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.nn_model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # 验证
            self.nn_model.eval()
            test_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    outputs = self.nn_model(batch_X)
                    loss = criterion(outputs, batch_y)
                    test_loss += loss.item()
            
            train_loss_avg = train_loss / len(train_loader)
            test_loss_avg = test_loss / len(test_loader)
            
            train_losses.append(train_loss_avg)
            test_losses.append(test_loss_avg)
            
            if (epoch + 1) % 5 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss_avg:.4f}, Test Loss: {test_loss_avg:.4f}')
        
        # 绘制loss曲线
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='训练损失')
        plt.plot(test_losses, label='测试损失')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title('神经网络训练损失曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f'{self.output_dir}/nn_loss_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 计算评估指标
        self.nn_model.eval()
        with torch.no_grad():
            y_pred_nn = self.nn_model(torch.FloatTensor(self.X_test_scaled)).numpy().flatten()
        
        self.nn_mae = mean_absolute_error(self.y_test, y_pred_nn)
        self.nn_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_nn))
        
        print(f"神经网络 - MAE: {self.nn_mae:.4f}, RMSE: {self.nn_rmse:.4f}")
        return self
    
    def train_random_forest(self, n_estimators=100, random_state=42):
        """训练随机森林模型"""
        print("正在训练随机森林模型...")
        
        self.rf_model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
        self.rf_model.fit(self.X_train_scaled, self.y_train)
        
        y_pred_rf = self.rf_model.predict(self.X_test_scaled)
        
        self.rf_mae = mean_absolute_error(self.y_test, y_pred_rf)
        self.rf_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_rf))
        
        print(f"随机森林 - MAE: {self.rf_mae:.4f}, RMSE: {self.rf_rmse:.4f}")
        return self
    
    def compare_models(self):
        """对比两种模型的性能"""
        print("\n模型性能对比:")
        print(f"{'指标':<10} {'神经网络':<15} {'随机森林':<15}")
        print(f"{'MAE':<10} {self.nn_mae:<15.4f} {self.rf_mae:<15.4f}")
        print(f"{'RMSE':<10} {self.nn_rmse:<15.4f} {self.rf_rmse:<15.4f}")
        
        # 绘制对比图
        metrics = ['MAE', 'RMSE']
        nn_scores = [self.nn_mae, self.nn_rmse]
        rf_scores = [self.rf_mae, self.rf_rmse]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.figure(figsize=(10, 6))
        plt.bar(x - width/2, nn_scores, width, label='神经网络', color='#1f77b4')
        plt.bar(x + width/2, rf_scores, width, label='随机森林', color='#ff7f0e')
        
        plt.xlabel('评估指标')
        plt.ylabel('分数')
        plt.title('神经网络与随机森林模型性能对比')
        plt.xticks(x, metrics)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.savefig(f'{self.output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 保存对比结果
        with open(f'{self.output_dir}/model_comparison.txt', 'w', encoding='utf-8') as f:
            f.write("模型性能对比结果\n")
            f.write("="*30 + "\n\n")
            f.write(f"神经网络 - MAE: {self.nn_mae:.4f}, RMSE: {self.nn_rmse:.4f}\n")
            f.write(f"随机森林 - MAE: {self.rf_mae:.4f}, RMSE: {self.rf_rmse:.4f}\n\n")
            f.write("分析结论:\n")
            if self.nn_rmse < self.rf_rmse:
                f.write("神经网络在该任务上表现更好，能够捕捉更复杂的非线性关系。\n")
            else:
                f.write("随机森林在该任务上表现更好，对于结构化表格数据具有优势。\n")
        
        return self
    
    def predict_demand(self, location_id, hour, day_of_week):
        """预测指定区域和时间的出行需求"""
        is_weekend = 1 if day_of_week in [5, 6] else 0
        is_rush_hour = 1 if ((hour >= 7 and hour <= 9) or (hour >= 17 and hour <= 19)) else 0
        
        features = np.array([[location_id, hour, day_of_week, is_weekend, is_rush_hour]])
        features_scaled = self.scaler.transform(features)
        
        # 使用表现更好的模型进行预测
        if self.nn_rmse < self.rf_rmse:
            with torch.no_grad():
                prediction = self.nn_model(torch.FloatTensor(features_scaled)).item()
        else:
            prediction = self.rf_model.predict(features_scaled)[0]
        
        return round(prediction)