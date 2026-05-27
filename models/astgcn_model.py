"""
AST-GCN (Adaptive Spatio-Temporal Graph Convolutional Network) 模型
改进版ST-GCN，解决以下问题：
1. 使用所有时间步的输出，而非只取最后一个
2. 自适应邻接矩阵学习，补充稀疏邻接矩阵
3. 空间感知解码器，保留站点空间关系
4. 全时序外部特征融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AdaptiveGraphLearning(nn.Module):
    """
    自适应图学习模块
    学习隐式的空间关系矩阵
    """
    def __init__(self, num_nodes, hidden_dim):
        super(AdaptiveGraphLearning, self).__init__()
        self.num_nodes = num_nodes
        
        self.node_emb1 = nn.Parameter(torch.randn(num_nodes, hidden_dim))
        self.node_emb2 = nn.Parameter(torch.randn(num_nodes, hidden_dim))
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.node_emb1)
        nn.init.xavier_uniform_(self.node_emb2)
    
    def forward(self):
        adj_adaptive = F.softmax(torch.matmul(self.node_emb1, self.node_emb2.T), dim=-1)
        return adj_adaptive


class MixedGraphConv(nn.Module):
    """
    混合图卷积
    结合预定义邻接矩阵和自适应邻接矩阵
    """
    def __init__(self, in_channels, out_channels, num_nodes, hidden_dim=64):
        super(MixedGraphConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.weight_pre = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        self.weight_adp = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        self.bias = nn.Parameter(torch.FloatTensor(out_channels))
        
        self.adaptive_graph = AdaptiveGraphLearning(num_nodes, hidden_dim)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_pre)
        nn.init.xavier_uniform_(self.weight_adp)
        nn.init.zeros_(self.bias)
    
    def forward(self, x, adj_predefined):
        """
        Args:
            x: (batch_size, num_nodes, in_channels)
            adj_predefined: (num_nodes, num_nodes)
        
        Returns:
            output: (batch_size, num_nodes, out_channels)
        """
        adj_adaptive = self.adaptive_graph()
        
        support_pre = torch.matmul(x, self.weight_pre)
        out_pre = torch.matmul(adj_predefined, support_pre)
        
        support_adp = torch.matmul(x, self.weight_adp)
        out_adp = torch.matmul(adj_adaptive, support_adp)
        
        output = out_pre + out_adp + self.bias
        
        return output


class TemporalAttention(nn.Module):
    """
    时间注意力模块
    对历史时间步进行加权聚合
    """
    def __init__(self, hidden_channels, num_heads=4):
        super(TemporalAttention, self).__init__()
        
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        
        self.query = nn.Linear(hidden_channels, hidden_channels)
        self.key = nn.Linear(hidden_channels, hidden_channels)
        self.value = nn.Linear(hidden_channels, hidden_channels)
        
        self.fc = nn.Linear(hidden_channels, hidden_channels)
        self.layer_norm = nn.LayerNorm(hidden_channels)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, num_nodes, hidden_channels)
        
        Returns:
            output: (batch_size, num_nodes, hidden_channels)
        """
        batch_size, seq_len, num_nodes, hidden_channels = x.shape
        
        x_flat = x.view(batch_size * num_nodes, seq_len, hidden_channels)
        
        Q = self.query(x_flat)
        K = self.key(x_flat)
        V = self.value(x_flat)
        
        Q = Q.view(batch_size * num_nodes, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size * num_nodes, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size * num_nodes, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(scores, dim=-1)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(batch_size * num_nodes, seq_len, hidden_channels)
        
        global_attn = attn.mean(dim=1).mean(dim=1)
        global_attn = global_attn.unsqueeze(-1)
        
        out = (out * global_attn).sum(dim=1)
        
        out = self.fc(out)
        out = self.layer_norm(out)
        
        out = out.view(batch_size, num_nodes, hidden_channels)
        
        return out


class GatedFusion(nn.Module):
    """
    门控融合模块
    融合外部特征和时空特征
    """
    def __init__(self, hidden_channels, external_dim):
        super(GatedFusion, self).__init__()
        
        self.gate = nn.Sequential(
            nn.Linear(hidden_channels + external_dim, hidden_channels),
            nn.Sigmoid()
        )
        
        self.transform = nn.Sequential(
            nn.Linear(hidden_channels + external_dim, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, x, external):
        """
        Args:
            x: (batch_size, num_nodes, hidden_channels)
            external: (batch_size, num_nodes, external_dim)
        
        Returns:
            output: (batch_size, num_nodes, hidden_channels)
        """
        combined = torch.cat([x, external], dim=-1)
        gate = self.gate(combined)
        transformed = self.transform(combined)
        
        return gate * transformed + (1 - gate) * x


class SpatialDecoder(nn.Module):
    """
    空间感知解码器
    保持站点空间关系，使用图卷积进行空间传播
    """
    def __init__(self, hidden_channels, output_channels, pred_len, num_nodes, external_dim, dropout=0.1):
        super(SpatialDecoder, self).__init__()
        
        self.hidden_channels = hidden_channels
        self.output_channels = output_channels
        self.pred_len = pred_len
        self.num_nodes = num_nodes
        
        self.input_proj = nn.Linear(output_channels + external_dim, hidden_channels)
        
        self.gru = nn.GRUCell(hidden_channels, hidden_channels)
        
        self.graph_conv = MixedGraphConv(hidden_channels, hidden_channels, num_nodes, hidden_channels // 2)
        
        self.output_fc = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, output_channels)
        )
        
        self.layer_norm = nn.LayerNorm(hidden_channels)
    
    def forward(self, encoder_output, adj, external_features, teacher_forcing_ratio=0.5, targets=None):
        """
        Args:
            encoder_output: (batch_size, num_nodes, hidden_channels)
            adj: (num_nodes, num_nodes)
            external_features: (batch_size, pred_len, num_nodes, external_dim)
            teacher_forcing_ratio: 训练时使用真实值的概率
            targets: (batch_size, pred_len, num_nodes, output_channels)
        
        Returns:
            outputs: (batch_size, pred_len, num_nodes, output_channels)
        """
        batch_size = encoder_output.size(0)
        device = encoder_output.device
        
        hidden = encoder_output.view(-1, self.hidden_channels)
        
        decoder_input = torch.zeros(batch_size, self.num_nodes, self.output_channels, device=device)
        
        outputs = []
        
        for t in range(self.pred_len):
            ext_t = external_features[:, t, :, :]
            decoder_input_combined = torch.cat([decoder_input, ext_t], dim=-1)
            
            gru_input = self.input_proj(decoder_input_combined)
            gru_input_flat = gru_input.view(-1, self.hidden_channels)
            
            hidden = self.gru(gru_input_flat, hidden)
            
            hidden_reshaped = hidden.view(batch_size, self.num_nodes, self.hidden_channels)
            
            hidden_gconv = self.graph_conv(hidden_reshaped, adj)
            
            hidden_gconv = F.relu(hidden_gconv)
            hidden_gconv_flat = hidden_gconv.reshape(-1, self.hidden_channels)
            hidden = hidden_gconv_flat + hidden
            
            hidden_norm = self.layer_norm(hidden)
            hidden_reshaped = hidden_norm.view(batch_size, self.num_nodes, self.hidden_channels)
            
            output = self.output_fc(hidden_reshaped)
            outputs.append(output)
            
            if targets is not None and torch.rand(1).item() < teacher_forcing_ratio:
                decoder_input = targets[:, t, :, :]
            else:
                decoder_input = output
        
        outputs = torch.stack(outputs, dim=1)
        
        return outputs


class ASTGCN(nn.Module):
    """
    AST-GCN: 自适应时空图卷积网络
    
    核心改进：
    1. 自适应图学习：学习隐式空间关系
    2. 时间注意力：聚合所有历史时间步
    3. 空间感知解码器：保持站点空间关系
    4. 全时序外部特征融合
    
    输入特征: [进站客流, 出站客流, 日周期正弦, 日周期余弦, 周周期正弦, 周周期余弦, 温度, 降雨量, 降雪量, 风力编码]
    """
    def __init__(self, num_nodes, in_channels, out_channels, hidden_channels, 
                 external_dim=8, kernel_size=3, pred_len=6, dropout=0.1):
        super(ASTGCN, self).__init__()
        
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.external_dim = external_dim
        self.pred_len = pred_len
        
        self.flow_dim = 2
        self.ext_dim = in_channels - self.flow_dim
        
        self.input_proj = nn.Sequential(
            nn.Linear(self.flow_dim + self.ext_dim, hidden_channels[0]),
            nn.LayerNorm(hidden_channels[0]),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.encoder_layers = nn.ModuleList()
        self.temporal_attn_layers = nn.ModuleList()
        
        for i in range(len(hidden_channels)):
            in_ch = hidden_channels[i-1] if i > 0 else hidden_channels[0]
            out_ch = hidden_channels[i]
            
            self.encoder_layers.append(
                MixedGraphConv(in_ch, out_ch, num_nodes, out_ch // 2)
            )
            
            self.temporal_attn_layers.append(
                TemporalAttention(out_ch, num_heads=4)
            )
        
        self.temporal_fusion = nn.Sequential(
            nn.Linear(sum(hidden_channels), hidden_channels[-1]),
            nn.LayerNorm(hidden_channels[-1]),
            nn.ReLU()
        )
        
        self.external_fusion = GatedFusion(hidden_channels[-1], external_dim)
        
        self.decoder = SpatialDecoder(
            hidden_channels[-1], out_channels, pred_len, num_nodes, external_dim, dropout
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x, adj, teacher_forcing_ratio=0.5, targets=None):
        """
        前向传播
        
        Args:
            x: (batch_size, seq_len, num_nodes, in_channels)
            adj: (num_nodes, num_nodes) 归一化邻接矩阵
            teacher_forcing_ratio: 训练时使用真实值的概率
            targets: (batch_size, pred_len, num_nodes, 2) 训练时的目标
        
        Returns:
            output: (batch_size, pred_len, num_nodes, 2)
        """
        batch_size, seq_len, num_nodes, in_channels = x.shape
        
        flow_features = x[:, :, :, :self.flow_dim]
        ext_features = x[:, :, :, self.flow_dim:]
        
        x_combined = torch.cat([flow_features, ext_features], dim=-1)
        x_proj = self.input_proj(x_combined)
        
        temporal_outputs = []
        
        for i, (gconv, t_attn) in enumerate(zip(self.encoder_layers, self.temporal_attn_layers)):
            x_gconv = []
            for t in range(seq_len):
                x_t = x_proj[:, t, :, :]
                x_t = gconv(x_t, adj)
                x_t = F.relu(x_t)
                x_gconv.append(x_t)
            
            x_gconv = torch.stack(x_gconv, dim=1)
            
            temporal_out = t_attn(x_gconv)
            temporal_outputs.append(temporal_out)
            
            if i < len(self.encoder_layers) - 1:
                x_proj = x_gconv
        
        temporal_concat = torch.cat(temporal_outputs, dim=-1)
        encoder_output = self.temporal_fusion(temporal_concat)
        
        external_features = ext_features[:, -self.pred_len:, :, :]
        if external_features.size(1) < self.pred_len:
            repeat_times = (self.pred_len + external_features.size(1) - 1) // external_features.size(1)
            external_features = external_features.repeat(1, repeat_times, 1, 1)
            external_features = external_features[:, :self.pred_len, :, :]
        
        encoder_output = self.external_fusion(encoder_output, external_features[:, 0, :, :])
        
        output = self.decoder(encoder_output, adj, external_features, teacher_forcing_ratio, targets)
        
        return output


def normalize_adjacency(adj):
    """
    对邻接矩阵进行归一化
    D^{-1/2} A D^{-1/2}
    """
    adj = adj + torch.eye(adj.size(0))
    degree = adj.sum(dim=1, keepdim=True)
    degree_inv_sqrt = torch.pow(degree, -0.5)
    degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.
    
    adj_normalized = degree_inv_sqrt * adj * degree_inv_sqrt.t()
    
    return adj_normalized


def create_astgcn_model(config_dict=None):
    """
    创建AST-GCN模型
    """
    from config import NUM_STATIONS, NUM_FEATURES, PREDICTION_LENGTH
    
    if config_dict is None:
        config_dict = {
            'num_nodes': NUM_STATIONS,
            'in_channels': NUM_FEATURES,
            'out_channels': 2,
            'hidden_channels': [128, 128, 256, 256],
            'kernel_size': 3,
            'dropout': 0.2,
        }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    external_dim = config_dict.get('in_channels', NUM_FEATURES) - 2
    
    model = ASTGCN(
        num_nodes=config_dict.get('num_nodes', NUM_STATIONS),
        in_channels=config_dict.get('in_channels', NUM_FEATURES),
        out_channels=config_dict.get('out_channels', 2),
        hidden_channels=config_dict.get('hidden_channels', [128, 128, 256, 256]),
        external_dim=external_dim,
        kernel_size=config_dict.get('kernel_size', 3),
        pred_len=PREDICTION_LENGTH,
        dropout=config_dict.get('dropout', 0.2)
    )
    
    return model.to(device)


if __name__ == '__main__':
    from config import NUM_FEATURES, NUM_STATIONS, HISTORY_LENGTH, PREDICTION_LENGTH, DEVICE
    
    batch_size = 32
    seq_len = HISTORY_LENGTH
    num_stations = NUM_STATIONS
    
    x = torch.randn(batch_size, seq_len, num_stations, NUM_FEATURES).to(DEVICE)
    adj = torch.randn(num_stations, num_stations).to(DEVICE)
    adj = (adj > 0.5).float()
    adj = normalize_adjacency(adj)
    
    model = create_astgcn_model()
    print(f"模型设备: {DEVICE}")
    print(f"输入形状: {x.shape}")
    print(f"邻接矩阵形状: {adj.shape}")
    
    output = model(x, adj)
    print(f"输出形状: {output.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
