"""
ST-LSTM (Spatial-Temporal LSTM) 模型
带有时间和空间注意力机制的地铁客流预测模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TemporalAttention(nn.Module):
    """
    时间注意力机制
    自适应地学习不同历史时间步的重要性
    """
    def __init__(self, hidden_size, num_heads=4):
        super(TemporalAttention, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size必须能被num_heads整除"
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim]))
        
        self.fc_out = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, hidden_size)
        Returns:
            output: (batch_size, seq_len, hidden_size)
            attention: (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / self.scale.to(x.device)
        attention = torch.softmax(energy, dim=-1)
        attention = self.dropout(attention)
        
        x = torch.matmul(attention, V)
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(batch_size, seq_len, self.hidden_size)
        
        output = self.fc_out(x)
        
        return output, attention


class SpatialAttention(nn.Module):
    """
    空间注意力机制
    学习站点间的动态空间相关性
    """
    def __init__(self, num_stations, hidden_size):
        super(SpatialAttention, self).__init__()
        self.num_stations = num_stations
        self.hidden_size = hidden_size
        
        # 学习站点间的注意力权重
        self.attention_fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 1)
        )
        
    def forward(self, x, adj_matrix=None):
        """
        Args:
            x: (batch_size, num_stations, hidden_size)
            adj_matrix: (num_stations, num_stations) 可选的邻接矩阵
        Returns:
            output: (batch_size, num_stations, hidden_size)
        """
        batch_size = x.shape[0]
        
        # 计算所有站点对之间的注意力
        x_i = x.unsqueeze(2).repeat(1, 1, self.num_stations, 1)  # (B, N, N, H)
        x_j = x.unsqueeze(1).repeat(1, self.num_stations, 1, 1)  # (B, N, N, H)
        
        # 拼接特征
        x_concat = torch.cat([x_i, x_j], dim=-1)  # (B, N, N, 2H)
        
        # 计算注意力分数
        attention = self.attention_fc(x_concat).squeeze(-1)  # (B, N, N)
        
        # 如果有邻接矩阵，加入先验信息
        if adj_matrix is not None:
            adj_matrix = adj_matrix.to(x.device)
            attention = attention + adj_matrix.unsqueeze(0)
        
        attention = F.softmax(attention, dim=-1)
        
        # 聚合邻居信息
        output = torch.matmul(attention, x)  # (B, N, H)
        
        return output, attention


class ExternalFactorFusion(nn.Module):
    """
    外部因素融合模块
    使用门控机制动态融合时间、天气等外部特征
    """
    def __init__(self, hidden_size, external_dim):
        super(ExternalFactorFusion, self).__init__()
        self.hidden_size = hidden_size
        self.external_dim = external_dim
        
        # 门控机制
        self.gate = nn.Sequential(
            nn.Linear(hidden_size + external_dim, hidden_size),
            nn.Sigmoid()
        )
        
        # 特征变换
        self.transform = nn.Sequential(
            nn.Linear(hidden_size + external_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
    def forward(self, hidden_state, external_features):
        """
        Args:
            hidden_state: (batch_size, hidden_size)
            external_features: (batch_size, external_dim)
        Returns:
            output: (batch_size, hidden_size)
        """
        combined = torch.cat([hidden_state, external_features], dim=-1)
        
        gate = self.gate(combined)
        transformed = self.transform(combined)
        
        output = gate * transformed + (1 - gate) * hidden_state
        
        return output


class ST_LSTM(nn.Module):
    """
    ST-LSTM: 带有时间和空间注意力机制的LSTM模型
    
    创新点：
    1. 双向LSTM提取时间特征
    2. 时间注意力机制关注重要历史时刻
    3. 空间注意力机制学习站点间动态相关性
    4. 外部因素门控融合
    5. 残差连接改善训练
    """
    def __init__(self, input_size, hidden_size, num_layers, num_stations, 
                 pred_len=6, external_dim=4, dropout=0.2, use_adj=False):
        super(ST_LSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_stations = num_stations
        self.pred_len = pred_len
        self.external_dim = external_dim
        self.use_adj = use_adj
        
        # 分离客流特征和外部特征
        self.flow_dim = 2  # 进站和出站
        self.ext_dim = input_size - self.flow_dim  # 外部特征维度
        
        # 双向LSTM编码器
        self.lstm = nn.LSTM(
            input_size=self.flow_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        lstm_output_size = hidden_size * 2
        
        # 时间注意力
        self.temporal_attention = TemporalAttention(lstm_output_size, num_heads=4)
        
        # 空间注意力
        self.spatial_attention = SpatialAttention(num_stations, lstm_output_size)
        
        # 外部因素融合
        self.external_fusion = ExternalFactorFusion(lstm_output_size, external_dim)
        
        # 残差连接的投影层
        self.residual_proj = nn.Linear(lstm_output_size, lstm_output_size)
        
        # 层归一化
        self.layer_norm1 = nn.LayerNorm(lstm_output_size)
        self.layer_norm2 = nn.LayerNorm(lstm_output_size)
        
        # 预测层 - 为每个站点和每个预测时间步
        self.pred_layers = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(lstm_output_size, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, 2)  # 进站和出站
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
        
        for station_layers in self.pred_layers:
            for pred_layer in station_layers:
                for m in pred_layer.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
    
    def forward(self, x, adj_matrix=None, external_features=None):
        """
        前向传播
        
        Args:
            x: (batch_size, seq_len, num_stations, input_size)
            adj_matrix: (num_stations, num_stations) 可选
            external_features: (batch_size, external_dim) 可选
        
        Returns:
            output: (batch_size, pred_len, num_stations, 2)
        """
        batch_size, seq_len, num_stations, input_size = x.shape
        
        # 分离客流特征和外部特征
        flow_features = x[:, :, :, :self.flow_dim]  # (B, T, N, 2)
        
        # 如果外部特征未提供，从输入中提取最后一个时间步的外部特征
        if external_features is None:
            external_features = x[:, -1, :, self.flow_dim:].mean(dim=1)  # (B, ext_dim)
        
        # 对每个站点分别处理时间序列
        station_outputs = []
        for s in range(num_stations):
            station_flow = flow_features[:, :, s, :]  # (B, T, 2)
            
            # LSTM编码
            lstm_out, _ = self.lstm(station_flow)  # (B, T, 2*H)
            
            # 时间注意力
            temporal_out, temporal_attn = self.temporal_attention(lstm_out)  # (B, T, 2*H)
            
            # 残差连接 + 层归一化
            temporal_out = self.layer_norm1(lstm_out + temporal_out)
            
            # 取最后一个时间步
            last_output = temporal_out[:, -1, :]  # (B, 2*H)
            station_outputs.append(last_output)
        
        # 堆叠所有站点的输出
        spatial_input = torch.stack(station_outputs, dim=1)  # (B, N, 2*H)
        
        # 空间注意力
        spatial_out, spatial_attn = self.spatial_attention(spatial_input, adj_matrix)
        
        # 残差连接 + 层归一化
        spatial_out = self.layer_norm2(spatial_input + spatial_out)
        
        # 外部因素融合
        fused_outputs = []
        for s in range(num_stations):
            station_hidden = spatial_out[:, s, :]  # (B, 2*H)
            fused = self.external_fusion(station_hidden, external_features)
            fused_outputs.append(fused)
        
        fused_tensor = torch.stack(fused_outputs, dim=1)  # (B, N, 2*H)
        
        # 预测未来多个时间步
        predictions = []
        for s in range(num_stations):
            station_hidden = fused_tensor[:, s, :]  # (B, 2*H)
            
            time_predictions = []
            for t in range(self.pred_len):
                pred = self.pred_layers[s][t](station_hidden)  # (B, 2)
                time_predictions.append(pred)
            
            station_pred = torch.stack(time_predictions, dim=1)  # (B, pred_len, 2)
            predictions.append(station_pred)
        
        output = torch.stack(predictions, dim=2)  # (B, pred_len, N, 2)
        
        return output


def create_stlstm_model(config_dict=None, adj_matrix=None):
    """
    创建ST-LSTM模型
    
    Args:
        config_dict: 模型配置字典
        adj_matrix: 邻接矩阵
    
    Returns:
        模型实例
    """
    from config import NUM_FEATURES, NUM_STATIONS, PREDICTION_LENGTH
    
    if config_dict is None:
        from config import STLSTM_CONFIG
        config_dict = STLSTM_CONFIG
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 外部特征维度 = 总特征 - 客流特征(进站+出站)
    external_dim = config_dict.get('input_size', NUM_FEATURES) - 2
    
    model = ST_LSTM(
        input_size=config_dict.get('input_size', NUM_FEATURES),
        hidden_size=config_dict.get('hidden_size', 128),
        num_layers=config_dict.get('num_layers', 2),
        num_stations=NUM_STATIONS,
        pred_len=PREDICTION_LENGTH,
        external_dim=external_dim,  # 动态计算：小时、星期、是否周末、温度、天气、风力
        dropout=config_dict.get('dropout', 0.2),
        use_adj=config_dict.get('use_adj', False)
    )
    
    return model.to(device)


if __name__ == '__main__':
    from config import NUM_FEATURES, NUM_STATIONS, HISTORY_LENGTH, PREDICTION_LENGTH, DEVICE
    
    batch_size = 32
    seq_len = HISTORY_LENGTH
    num_stations = NUM_STATIONS
    
    x = torch.randn(batch_size, seq_len, num_stations, NUM_FEATURES).to(DEVICE)
    
    model = create_stlstm_model()
    print(f"模型设备: {DEVICE}")
    print(f"输入形状: {x.shape}")
    
    output = model(x)
    print(f"输出形状: {output.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
