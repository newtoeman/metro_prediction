"""
LSTM模型用于地铁短时客流预测
"""

import torch
import torch.nn as nn


class FlowLSTM(nn.Module):
    """
    基于LSTM的客流预测模型
    
    模型结构:
    1. 时间特征提取: 使用双层LSTM处理历史时间序列
    2. 空间特征融合: 融合站点特征
    3. 多步预测: 输出多个时间步的预测结果
    """
    
    def __init__(self, input_size, hidden_size, num_layers, output_size, num_stations=81, pred_len=6, dropout=0.2, bidirectional=False):
        """
        初始化LSTM模型
        
        Args:
            input_size: 输入特征维度 (单个站点的特征数)
            hidden_size: LSTM隐藏层维度
            num_layers: LSTM层数
            output_size: 输出维度 (num_stations * 2 for in/out flow)
            num_stations: 站点数量
            pred_len: 预测时间步长度
            dropout: Dropout比率
            bidirectional: 是否使用双向LSTM
        """
        super(FlowLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.bidirectional = bidirectional
        self.num_stations = num_stations
        self.pred_len = pred_len
        
        # 输入维度是单个站点的特征数
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # 为每个站点和每个预测时间步创建一个输出层
        self.fc_layers = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(lstm_output_size, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, 2)  # 每个站点输出进站和出站
                ) for _ in range(pred_len)
            ]) for _ in range(num_stations)
        ])
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                n = param.size(0)
                param.data[n//4:n//2].fill_(1)
        
        for station_layers in self.fc_layers:
            for fc_layer in station_layers:
                for m in fc_layer.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, seq_len, num_stations, input_size)
        
        Returns:
            output: 预测结果 (batch_size, pred_len, num_stations, 2)
        """
        batch_size, seq_len, num_stations, input_size = x.shape
        
        # 对每个站点分别处理
        station_outputs = []
        for s in range(num_stations):
            station_x = x[:, :, s, :]  # (batch_size, seq_len, input_size)
            
            lstm_out, _ = self.lstm(station_x)
            last_output = lstm_out[:, -1, :]  # (batch_size, hidden_size)
            
            # 为每个预测时间步生成输出
            time_outputs = []
            for t in range(self.pred_len):
                out = self.fc_layers[s][t](last_output)  # (batch_size, 2)
                time_outputs.append(out)
            
            station_output = torch.stack(time_outputs, dim=1)  # (batch_size, pred_len, 2)
            station_outputs.append(station_output)
        
        # 合并所有站点的输出
        output = torch.stack(station_outputs, dim=2)  # (batch_size, pred_len, num_stations, 2)
        
        return output


class MultiStationLSTM(nn.Module):
    """
    多站点LSTM模型 - 分别为每个站点预测
    
    特点:
    - 保持站点间的独立性
    - 使用共享的LSTM层提取时间特征
    - 每个站点有独立的输出层
    """
    
    def __init__(self, input_size, hidden_size, num_layers, num_stations, output_size_per_station=2, dropout=0.2):
        """
        Args:
            input_size: 输入特征维度
            hidden_size: LSTM隐藏层维度
            num_layers: LSTM层数
            num_stations: 站点数量
            output_size_per_station: 每个站点的输出维度 (进站+出站=2)
            dropout: Dropout比率
        """
        super(MultiStationLSTM, self).__init__()
        
        self.num_stations = num_stations
        self.output_size_per_station = output_size_per_station
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size_per_station)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                n = param.size(0)
                param.data[n//4:n//2].fill_(1)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, num_stations, input_size)
        
        Returns:
            output: (batch_size, num_stations, output_size_per_station)
        """
        batch_size, seq_len, num_stations, input_size = x.shape
        
        outputs = []
        for s in range(num_stations):
            station_x = x[:, :, s, :]
            
            lstm_out, _ = self.lstm(station_x)
            
            attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
            context = torch.sum(attention_weights * lstm_out, dim=1)
            
            out = self.fc(context)
            outputs.append(out)
        
        output = torch.stack(outputs, dim=1)
        
        return output


def create_model(model_type='lstm', config_dict=None):
    """
    创建模型实例
    
    Args:
        model_type: 模型类型 ('simple_lstm', 'multi_station_lstm')
        config_dict: 模型配置字典
    
    Returns:
        模型实例
    """
    from config import NUM_FEATURES, NUM_STATIONS
    
    if config_dict is None:
        from config import LSTM_CONFIG
        config_dict = LSTM_CONFIG
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_type == 'simple_lstm':
        from config import PREDICTION_LENGTH
        model = FlowLSTM(
            input_size=config_dict.get('input_size', NUM_FEATURES),
            hidden_size=config_dict.get('hidden_size', 128),
            num_layers=config_dict.get('num_layers', 2),
            output_size=config_dict.get('output_size', NUM_STATIONS * 2),
            num_stations=NUM_STATIONS,
            pred_len=PREDICTION_LENGTH,
            dropout=config_dict.get('dropout', 0.2),
            bidirectional=config_dict.get('bidirectional', False)
        )
    elif model_type == 'multi_station_lstm':
        model = MultiStationLSTM(
            input_size=config_dict.get('input_size', NUM_FEATURES),
            hidden_size=config_dict.get('hidden_size', 128),
            num_layers=config_dict.get('num_layers', 2),
            num_stations=config_dict.get('num_stations', NUM_STATIONS),
            output_size_per_station=2,
            dropout=config_dict.get('dropout', 0.2)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model.to(device)


if __name__ == '__main__':
    from config import LSTM_CONFIG, NUM_FEATURES, NUM_STATIONS, HISTORY_LENGTH, DEVICE
    
    batch_size = 32
    seq_len = HISTORY_LENGTH
    num_stations = NUM_STATIONS
    
    x = torch.randn(batch_size, seq_len, num_stations, NUM_FEATURES).to(DEVICE)
    
    model = create_model('simple_lstm', LSTM_CONFIG)
    print(f"模型设备: {DEVICE}")
    print(f"输入形状: {x.shape}")
    
    output = model(x)
    print(f"输出形状: {output.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
