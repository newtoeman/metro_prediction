"""
地铁短时客流预测 - 数据预处理模块
负责加载、清洗、聚合客流数据，并与天气数据融合
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from tqdm import tqdm
import config


def load_roadmap(filepath):
    """加载站点拓扑邻接矩阵"""
    print("加载站点拓扑矩阵...")
    df = pd.read_csv(filepath, index_col=0)
    adj_matrix = df.values.astype(np.float32)
    return adj_matrix


def load_weather_data(filepath):
    """加载并解析天气数据，将天气状况转换为降雨量和降雪量"""
    print("加载天气数据...")
    df = pd.read_csv(filepath)
    
    rainfall_map = {
        '小雨': 5.0,
        '中雨': 17.5,
        '大雨': 37.0,
        '阵雨': 5.0,
    }
    
    snowfall_map = {
        '小雪': 1.25,
        '中雪': 3.7,
        '大雪': 7.5,
    }
    
    def parse_weather(weather_str):
        weather_parts = weather_str.replace('转', '/').split('/')
        max_rainfall = 0.0
        max_snowfall = 0.0
        
        for part in weather_parts:
            part = part.strip()
            if part in rainfall_map:
                max_rainfall = max(max_rainfall, rainfall_map[part])
            elif part in snowfall_map:
                max_snowfall = max(max_snowfall, snowfall_map[part])
        
        return max_rainfall, max_snowfall
    
    weather_dict = {}
    
    for _, row in df.iterrows():
        date_str = row['日期'].replace('年', '-').replace('月', '-').replace('日', '')
        
        temp_range = row['气温'].split('/')
        temp_avg = (float(temp_range[0]) + float(temp_range[1])) / 2
        
        weather_str = row['天气状况']
        rainfall, snowfall = parse_weather(weather_str)
        
        wind_info = row['风力风向'].split('/')[0]
        wind_speed = 1
        if '3-4级' in wind_info or '3-4' in wind_info:
            wind_speed = 2
        elif '1-2级' in wind_info or '1-2' in wind_info:
            wind_speed = 1
        else:
            wind_speed = 0
            
        weather_dict[date_str] = {
            'temperature': temp_avg,
            'rainfall': rainfall,
            'snowfall': snowfall,
            'wind_speed': wind_speed
        }
    
    return weather_dict


def filter_operating_hours(df):
    """
    过滤地铁运营时间内的数据 (6:00 - 23:00)
    """
    df['time'] = pd.to_datetime(df['time'])
    df['hour'] = df['time'].dt.hour
    
    mask = (df['hour'] >= config.OPERATING_START_HOUR) & (df['hour'] < config.OPERATING_END_HOUR)
    return df[mask].copy()


def aggregate_flow_by_interval(df, interval_minutes=10):
    """
    按时间间隔聚合客流数据
    
    Args:
        df: 刷卡记录DataFrame
        interval_minutes: 时间间隔（分钟）
    
    Returns:
        聚合后的DataFrame，包含每个站点每个时间窗口的进出站人数
    """
    df['time'] = pd.to_datetime(df['time'])
    
    df['time_slot'] = df['time'].dt.floor(f'{interval_minutes}min')
    
    aggregated = df.groupby(['time_slot', 'stationID', 'status']).size().unstack(fill_value=0)
    aggregated.columns = ['out_flow', 'in_flow']
    aggregated = aggregated.reset_index()
    
    return aggregated


def create_time_features(df):
    """创建时间特征"""
    df['hour'] = df['time_slot'].dt.hour
    df['minute'] = df['time_slot'].dt.minute
    df['time_slot_index'] = (df['hour'] - config.OPERATING_START_HOUR) * 60 // config.TIME_INTERVAL + df['minute'] // config.TIME_INTERVAL
    
    df['day_of_week'] = df['time_slot'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    df['time_of_day'] = df['hour'] + df['minute'] / 60.0
    
    return df


def process_single_day(date_str, data_dir, weather_dict):
    """
    处理单日数据
    
    Args:
        date_str: 日期字符串 '2019-01-xx'
        data_dir: 数据目录路径
        weather_dict: 天气数据字典
    
    Returns:
        当日所有站点的客流矩阵 (num_intervals, num_stations, 2) - [进站, 出站]
    """
    filepath = os.path.join(data_dir, f'record_{date_str}.csv')
    
    if not os.path.exists(filepath):
        print(f"文件不存在: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    
    df = filter_operating_hours(df)
    
    if len(df) == 0:
        print(f"日期 {date_str} 没有运营时间内的数据")
        return None
    
    aggregated = aggregate_flow_by_interval(df, config.TIME_INTERVAL)
    
    aggregated = create_time_features(aggregated)
    
    num_intervals = config.INTERVALS_PER_DAY
    num_stations = config.NUM_STATIONS
    
    flow_matrix = np.zeros((num_intervals, num_stations, 2), dtype=np.float32)
    
    for _, row in aggregated.iterrows():
        slot_idx = int(row['time_slot_index'])
        station_id = int(row['stationID'])
        
        if 0 <= slot_idx < num_intervals and 0 <= station_id < num_stations:
            flow_matrix[slot_idx, station_id, 0] = row['in_flow']
            flow_matrix[slot_idx, station_id, 1] = row['out_flow']
    
    return flow_matrix


def build_feature_matrix(flow_matrix, weather_dict, date_str):
    """
    构建包含时间特征和天气特征的完整特征矩阵
    使用正余弦时间编码来捕捉周期性特征
    
    Args:
        flow_matrix: 原始客流矩阵 (num_intervals, num_stations, 2)
        weather_dict: 天气数据字典
        date_str: 日期字符串
    
    Returns:
        特征矩阵 (num_intervals, num_stations, num_features)
        特征包括: [进站客流, 出站客流, 日周期正弦, 日周期余弦, 周周期正弦, 周周期余弦, 温度, 降雨量, 降雪量, 风力编码]
    """
    num_intervals, num_stations, _ = flow_matrix.shape
    
    weather_data = weather_dict.get(date_str, {'temperature': 10, 'rainfall': 0, 'snowfall': 0, 'wind_speed': 1})
    
    features = np.zeros((num_intervals, num_stations, config.NUM_FEATURES), dtype=np.float32)
    
    operating_minutes_per_day = (config.OPERATING_END_HOUR - config.OPERATING_START_HOUR) * 60
    
    date_obj = datetime.strptime(date_str, '%Y-%m-%d')
    day_of_week = date_obj.weekday()
    
    rainfall_max = 50.0
    snowfall_max = 10.0
    
    for t in range(num_intervals):
        minutes_from_start = t * config.TIME_INTERVAL
        
        time_of_day_angle = 2 * np.pi * minutes_from_start / operating_minutes_per_day
        time_of_day_sin = np.sin(time_of_day_angle)
        time_of_day_cos = np.cos(time_of_day_angle)
        
        day_of_week_angle = 2 * np.pi * day_of_week / 7
        day_of_week_sin = np.sin(day_of_week_angle)
        day_of_week_cos = np.cos(day_of_week_angle)
        
        for s in range(num_stations):
            features[t, s, 0] = flow_matrix[t, s, 0]
            features[t, s, 1] = flow_matrix[t, s, 1]
            features[t, s, 2] = time_of_day_sin
            features[t, s, 3] = time_of_day_cos
            features[t, s, 4] = day_of_week_sin
            features[t, s, 5] = day_of_week_cos
            features[t, s, 6] = (weather_data['temperature'] + 10) / 30.0
            features[t, s, 7] = weather_data['rainfall'] / rainfall_max
            features[t, s, 8] = weather_data['snowfall'] / snowfall_max
            features[t, s, 9] = weather_data['wind_speed'] / 3.0
    
    return features


def create_sequences(features, history_length, prediction_length):
    """
    创建时间序列样本
    
    Args:
        features: 特征矩阵 (num_intervals, num_stations, num_features)
        history_length: 历史序列长度
        prediction_length: 预测序列长度
    
    Returns:
        X: 输入序列 (num_samples, history_length, num_stations, num_features)
        Y: 目标序列 (num_samples, prediction_length, num_stations, 2)
    """
    num_intervals, num_stations, num_features = features.shape
    
    X, Y = [], []
    
    for i in range(num_intervals - history_length - prediction_length + 1):
        x_seq = features[i:i+history_length]
        
        y_seq = features[i+history_length:i+history_length+prediction_length, :, :2]
        
        X.append(x_seq)
        Y.append(y_seq)
    
    return np.array(X), np.array(Y)


def load_and_process_all_data():
    """
    加载并处理所有日期的数据
    
    Returns:
        X: 所有样本的输入序列
        Y: 所有样本的目标序列
        dates: 对应的日期列表
    """
    data_dir = config.DATA_DIR
    roadmap_path = os.path.join(data_dir, 'Metro_roadMap.csv')
    weather_path = os.path.join(data_dir, 'weather_hangzhou.csv')
    
    adj_matrix = load_roadmap(roadmap_path)
    weather_dict = load_weather_data(weather_path)
    
    np.save(os.path.join(config.PROCESSED_DIR, 'adj_matrix.npy'), adj_matrix)
    print(f"邻接矩阵已保存: {os.path.join(config.PROCESSED_DIR, 'adj_matrix.npy')}")
    
    all_X, all_Y, all_dates = [], [], []
    
    for date_str in tqdm(config.TRAIN_DATES, desc="处理日期数据"):
        flow_matrix = process_single_day(date_str, data_dir, weather_dict)
        
        if flow_matrix is None:
            continue
        
        features = build_feature_matrix(flow_matrix, weather_dict, date_str)
        
        X, Y = create_sequences(features, config.HISTORY_LENGTH, config.PREDICTION_LENGTH)
        
        if len(X) > 0:
            all_X.append(X)
            all_Y.append(Y)
            all_dates.extend([date_str] * len(X))
    
    X = np.concatenate(all_X, axis=0)
    Y = np.concatenate(all_Y, axis=0)
    
    print(f"\n数据处理完成!")
    print(f"总样本数: {X.shape[0]}")
    print(f"输入形状: {X.shape}")
    print(f"目标形状: {Y.shape}")
    
    np.save(os.path.join(config.PROCESSED_DIR, 'X_train.npy'), X)
    np.save(os.path.join(config.PROCESSED_DIR, 'Y_train.npy'), Y)
    
    return X, Y


def split_data(X, Y, dates=None):
    """
    划分训练集、验证集和测试集
    
    Args:
        X: 输入数据
        Y: 目标数据
        dates: 对应的日期列表
    
    Returns:
        划分后的数据集
    """
    num_samples = len(X)
    indices = np.arange(num_samples)
    np.random.seed(config.RANDOM_SEED)
    np.random.shuffle(indices)
    
    train_size = int(num_samples * config.TRAIN_RATIO)
    val_size = int(num_samples * config.VAL_RATIO)
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]
    
    train_data = {'X': X[train_idx], 'Y': Y[train_idx]}
    val_data = {'X': X[val_idx], 'Y': Y[val_idx]}
    test_data = {'X': X[test_idx], 'Y': Y[test_idx]}
    
    print(f"\n数据划分完成:")
    print(f"训练集: {len(train_idx)} 样本")
    print(f"验证集: {len(val_idx)} 样本")
    print(f"测试集: {len(test_idx)} 样本")
    
    return train_data, val_data, test_data


def preprocess_pipeline():
    """
    完整的数据预处理流程
    """
    print("="*50)
    print("开始数据预处理...")
    print("="*50)
    
    X, Y = load_and_process_all_data()
    
    train_data, val_data, test_data = split_data(X, Y)
    
    print("\n预处理完成! 数据已保存到 processed_data 目录")
    
    return train_data, val_data, test_data


if __name__ == '__main__':
    train_data, val_data, test_data = preprocess_pipeline()
