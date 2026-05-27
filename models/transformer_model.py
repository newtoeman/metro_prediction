"""
Transformer模型用于地铁短时客流预测
时空融合的Transformer架构
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """
    正弦位置编码
    """
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class StationEmbedding(nn.Module):
    """
    站点嵌入层
    """
    def __init__(self, num_stations, embedding_dim):
        super(StationEmbedding, self).__init__()
        self.embedding = nn.Embedding(num_stations, embedding_dim)
        
    def forward(self, batch_size, device):
        station_ids = torch.arange(self.embedding.num_embeddings, device=device)
        embeddings = self.embedding(station_ids)
        return embeddings.unsqueeze(0).expand(batch_size, -1, -1)


class TemporalTransformerEncoder(nn.Module):
    """
    时间维度Transformer编码器
    处理每个站点的时间序列
    """
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, dropout=0.1):
        super(TemporalTransformerEncoder, self).__init__()
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x, src_mask=None):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        return self.encoder(x, src_mask)


class SpatialTransformerEncoder(nn.Module):
    """
    空间维度Transformer编码器
    处理站点间的空间关系
    """
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, num_stations, dropout=0.1):
        super(SpatialTransformerEncoder, self).__init__()
        
        self.num_stations = num_stations
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.station_pos_embedding = nn.Parameter(torch.randn(1, num_stations, d_model))
        
    def forward(self, x, adj_matrix=None):
        """
        Args:
            x: (batch_size, num_stations, d_model)
            adj_matrix: 可选邻接矩阵
        Returns:
            output: (batch_size, num_stations, d_model)
        """
        x = x + self.station_pos_embedding
        
        if adj_matrix is not None:
            batch_size = x.shape[0]
            adj_bias = adj_matrix.unsqueeze(0).expand(batch_size, -1, -1)
            src_mask = (adj_bias == 0).float() * (-1e9)
            return self.encoder(x, src_mask=src_mask)
        
        return self.encoder(x)


class FlowTransformer(nn.Module):
    """
    基于Transformer的客流预测模型
    
    架构特点:
    1. 时间Transformer: 捕捉时间序列依赖
    2. 空间Transformer: 捕捉站点间空间关系
    3. 共享预测层 + 站点嵌入
    4. 外部特征融合
    """
    def __init__(self, input_size, d_model, nhead, num_encoder_layers, 
                 dim_feedforward, num_stations, pred_len=6, 
                 external_dim=4, dropout=0.1, use_adj=False):
        super(FlowTransformer, self).__init__()
        
        self.input_size = input_size
        self.d_model = d_model
        self.num_stations = num_stations
        self.pred_len = pred_len
        self.external_dim = external_dim
        self.use_adj = use_adj
        
        self.flow_dim = 2
        self.time_dim = 4
        
        self.input_projection = nn.Linear(self.flow_dim + self.time_dim, d_model)
        
        self.station_embedding = StationEmbedding(num_stations, d_model)
        
        self.positional_encoding = PositionalEncoding(d_model, max_len=512, dropout=dropout)
        
        self.temporal_encoder = TemporalTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        
        self.spatial_encoder = SpatialTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=1,
            dim_feedforward=dim_feedforward,
            num_stations=num_stations,
            dropout=dropout
        )
        
        self.external_fusion = nn.Sequential(
            nn.Linear(d_model + external_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        
        self.shared_pred_layer = nn.Sequential(
            nn.Linear(d_model + d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, self.flow_dim),
            nn.Softplus()
        )
        
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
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
        device = x.device
        
        flow_features = x[:, :, :, :self.flow_dim]
        time_features = x[:, :, :, self.flow_dim:self.flow_dim + self.time_dim]
        weather_features = x[:, -1, :, self.flow_dim + self.time_dim:]
        
        if external_features is None:
            external_features = weather_features.mean(dim=1)
        
        flow_time_features = torch.cat([flow_features, time_features], dim=-1)
        x_proj = self.input_projection(flow_time_features)
        
        station_emb = self.station_embedding(batch_size, device)
        x_proj = x_proj + station_emb.unsqueeze(1)
        
        temporal_outputs = []
        for s in range(num_stations):
            station_seq = x_proj[:, :, s, :]
            station_seq = self.positional_encoding(station_seq)
            temporal_out = self.temporal_encoder(station_seq)
            temporal_out = self.layer_norm1(station_seq + temporal_out)
            temporal_outputs.append(temporal_out[:, -1, :])
        
        temporal_out = torch.stack(temporal_outputs, dim=1)
        
        spatial_out = self.spatial_encoder(temporal_out, adj_matrix)
        spatial_out = self.layer_norm2(temporal_out + spatial_out)
        
        external_expanded = external_features.unsqueeze(1).expand(-1, num_stations, -1)
        fused = torch.cat([spatial_out, external_expanded], dim=-1)
        fused = self.external_fusion(fused)
        
        predictions = []
        for t in range(self.pred_len):
            pred_input = torch.cat([fused, station_emb], dim=-1)
            pred = self.shared_pred_layer(pred_input)
            predictions.append(pred)
        
        output = torch.stack(predictions, dim=1)
        
        return output


def create_transformer_model(config_dict=None, adj_matrix=None):
    """
    创建Transformer模型
    
    Args:
        config_dict: 模型配置字典
        adj_matrix: 邻接矩阵
    
    Returns:
        模型实例
    """
    from config import NUM_FEATURES, NUM_STATIONS, PREDICTION_LENGTH
    
    if config_dict is None:
        from config import TRANSFORMER_CONFIG
        config_dict = TRANSFORMER_CONFIG
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    external_dim = 4
    
    model = FlowTransformer(
        input_size=config_dict.get('input_size', NUM_FEATURES),
        d_model=config_dict.get('d_model', 128),
        nhead=config_dict.get('nhead', 8),
        num_encoder_layers=config_dict.get('num_encoder_layers', 3),
        dim_feedforward=config_dict.get('dim_feedforward', 512),
        num_stations=NUM_STATIONS,
        pred_len=PREDICTION_LENGTH,
        external_dim=external_dim,
        dropout=config_dict.get('dropout', 0.1),
        use_adj=config_dict.get('use_adj', False)
    )
    
    return model.to(device)


if __name__ == '__main__':
    from config import NUM_FEATURES, NUM_STATIONS, HISTORY_LENGTH, PREDICTION_LENGTH, DEVICE
    
    batch_size = 32
    seq_len = HISTORY_LENGTH
    num_stations = NUM_STATIONS
    
    x = torch.randn(batch_size, seq_len, num_stations, NUM_FEATURES).to(DEVICE)
    
    model = create_transformer_model()
    print(f"模型设备: {DEVICE}")
    print(f"输入形状: {x.shape}")
    
    output = model(x)
    print(f"输出形状: {output.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    print(f"\n输出范围检查 (应为非负):")
    print(f"最小值: {output.min().item():.4f}")
    print(f"最大值: {output.max().item():.4f}")
