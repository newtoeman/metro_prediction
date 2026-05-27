"""
ST-GCN (Spatio-Temporal Graph Convolutional Network) 模型
参考 STGCN 论文设计，实现时空同步建模

核心改进：
1. 时空同步建模：时间和空间特征交错提取，而非先时间后空间
2. 图卷积网络：使用GCN进行空间建模，利用邻接矩阵先验
3. 时间卷积网络：使用因果卷积进行时间建模，保留时序因果性
4. 外部特征融合：每个站点独立的外部特征，门控融合
5. 解码器：Seq2Seq架构进行多步预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os


class GraphConv(nn.Module):
    """
    图卷积层
    使用邻接矩阵进行空间特征聚合
    """
    def __init__(self, in_channels, out_channels, num_nodes, bias=True):
        super(GraphConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_nodes = num_nodes
        
        self.weight = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x, adj):
        """
        Args:
            x: (batch_size, num_nodes, in_channels)
            adj: (num_nodes, num_nodes) 归一化邻接矩阵
        
        Returns:
            output: (batch_size, num_nodes, out_channels)
        """
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj, support)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output


class TemporalConv(nn.Module):
    """
    时间卷积层
    使用因果卷积进行时间建模
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super(TemporalConv, self).__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            dilation=(dilation, 1),
            padding=(self.padding, 0)
        )
        self.bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, in_channels, seq_len, num_nodes)
        
        Returns:
            output: (batch_size, out_channels, seq_len, num_nodes)
        """
        x = self.conv(x)
        x = self.bn(x)
        
        if self.padding > 0:
            x = x[:, :, :-self.padding, :]
        
        return x


class STBlock(nn.Module):
    """
    时空融合块
    结构: Temporal -> Graph -> Temporal
    """
    def __init__(self, in_channels, out_channels, num_nodes, kernel_size=3, dilation=1, dropout=0.1):
        super(STBlock, self).__init__()
        
        self.temporal1 = TemporalConv(in_channels, out_channels, kernel_size, dilation)
        self.graph = GraphConv(out_channels, out_channels, num_nodes)
        self.temporal2 = TemporalConv(out_channels, out_channels, kernel_size, dilation)
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
    
    def forward(self, x, adj):
        """
        Args:
            x: (batch_size, in_channels, seq_len, num_nodes)
            adj: (num_nodes, num_nodes)
        
        Returns:
            output: (batch_size, out_channels, seq_len, num_nodes)
        """
        residual = x
        if self.residual is not None:
            residual = self.residual(residual)
        
        x = self.temporal1(x)
        x = F.relu(x)
        
        batch_size, channels, seq_len, num_nodes = x.shape
        x_temporal = x.permute(0, 2, 3, 1).contiguous()
        x_temporal = x_temporal.view(batch_size * seq_len, num_nodes, channels)
        x_temporal = self.graph(x_temporal, adj)
        x_temporal = x_temporal.view(batch_size, seq_len, num_nodes, channels)
        x = x_temporal.permute(0, 3, 1, 2).contiguous()
        
        x = F.relu(x)
        x = self.temporal2(x)
        
        x = self.bn(x)
        x = self.dropout(x)
        
        x = F.relu(x + residual)
        
        return x


class ExternalFusion(nn.Module):
    """
    外部特征融合模块
    每个站点独立融合外部特征
    """
    def __init__(self, hidden_channels, external_dim, num_nodes):
        super(ExternalFusion, self).__init__()
        
        self.gate = nn.Sequential(
            nn.Linear(hidden_channels + external_dim, hidden_channels),
            nn.Sigmoid()
        )
        
        self.transform = nn.Sequential(
            nn.Linear(hidden_channels + external_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, x, external_features):
        """
        Args:
            x: (batch_size, num_nodes, hidden_channels)
            external_features: (batch_size, num_nodes, external_dim)
        
        Returns:
            output: (batch_size, num_nodes, hidden_channels)
        """
        combined = torch.cat([x, external_features], dim=-1)
        
        gate = self.gate(combined)
        transformed = self.transform(combined)
        
        output = gate * transformed + (1 - gate) * x
        
        return output


class Decoder(nn.Module):
    """
    解码器
    使用GRU进行自回归多步预测
    将所有站点展平后统一处理
    """
    def __init__(self, hidden_channels, output_channels, pred_len, num_nodes, dropout=0.1):
        super(Decoder, self).__init__()
        
        self.hidden_channels = hidden_channels
        self.output_channels = output_channels
        self.pred_len = pred_len
        self.num_nodes = num_nodes
        
        self.gru = nn.GRU(
            input_size=hidden_channels,
            hidden_size=hidden_channels,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, output_channels)
        )
        
        self.input_proj = nn.Linear(output_channels, hidden_channels)
    
    def forward(self, encoder_output, teacher_forcing_ratio=0.5, targets=None):
        """
        Args:
            encoder_output: (batch_size, num_nodes, hidden_channels)
            teacher_forcing_ratio: 训练时使用真实值的概率
            targets: (batch_size, pred_len, num_nodes, 2) 训练时的目标
        
        Returns:
            outputs: (batch_size, pred_len, num_nodes, 2)
        """
        batch_size, num_nodes, hidden_channels = encoder_output.shape
        
        encoder_output_flat = encoder_output.view(batch_size * num_nodes, hidden_channels)
        
        hidden = encoder_output_flat.unsqueeze(0).repeat(2, 1, 1)
        
        decoder_input = torch.zeros(batch_size * num_nodes, self.output_channels, device=encoder_output.device)
        
        outputs = []
        
        for t in range(self.pred_len):
            decoder_input_proj = self.input_proj(decoder_input)
            
            gru_input = decoder_input_proj.unsqueeze(1)
            gru_out, hidden = self.gru(gru_input, hidden)
            gru_out = gru_out.squeeze(1)
            
            output = self.fc(gru_out)
            outputs.append(output)
            
            if targets is not None and torch.rand(1).item() < teacher_forcing_ratio:
                target_t = targets[:, t, :, :].contiguous().view(batch_size * num_nodes, self.output_channels)
                decoder_input = target_t
            else:
                decoder_input = output
        
        outputs = torch.stack(outputs, dim=1)
        outputs = outputs.view(batch_size, self.pred_len, num_nodes, self.output_channels)
        
        return outputs


class STGCN(nn.Module):
    """
    ST-GCN: 时空图卷积网络
    
    核心设计：
    1. 多层时空块交错提取时空特征
    2. 图卷积利用邻接矩阵进行空间建模
    3. 时间卷积捕获时序依赖
    4. 外部特征门控融合
    5. 解码器进行多步预测
    """
    def __init__(self, num_nodes, in_channels, out_channels, hidden_channels, 
                 external_dim=6, kernel_size=3, pred_len=6, dropout=0.1):
        super(STGCN, self).__init__()
        
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.external_dim = external_dim
        self.pred_len = pred_len
        
        self.flow_dim = 2
        self.ext_dim = in_channels - self.flow_dim
        
        self.input_proj = nn.Linear(self.flow_dim, hidden_channels[0])
        
        self.st_blocks = nn.ModuleList()
        for i in range(len(hidden_channels)):
            in_ch = hidden_channels[i-1] if i > 0 else hidden_channels[0]
            out_ch = hidden_channels[i]
            dilation = 2 ** i
            
            self.st_blocks.append(
                STBlock(in_ch, out_ch, num_nodes, kernel_size, dilation, dropout)
            )
        
        self.external_fusion = ExternalFusion(hidden_channels[-1], external_dim, num_nodes)
        
        self.output_proj = nn.Linear(hidden_channels[-1], hidden_channels[-1])
        
        self.decoder = Decoder(hidden_channels[-1], out_channels, pred_len, num_nodes, dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x, adj, external_features=None, teacher_forcing_ratio=0.5, targets=None):
        """
        前向传播
        
        Args:
            x: (batch_size, seq_len, num_nodes, in_channels)
            adj: (num_nodes, num_nodes) 归一化邻接矩阵
            external_features: (batch_size, num_nodes, external_dim) 外部特征
            teacher_forcing_ratio: 训练时使用真实值的概率
            targets: (batch_size, pred_len, num_nodes, 2) 训练时的目标
        
        Returns:
            output: (batch_size, pred_len, num_nodes, 2)
        """
        batch_size, seq_len, num_nodes, in_channels = x.shape
        
        flow_features = x[:, :, :, :self.flow_dim]
        
        if external_features is None:
            external_features = x[:, -1, :, self.flow_dim:]
        
        x_flow = flow_features.permute(0, 3, 1, 2)
        x_proj = self.input_proj(x_flow.permute(0, 2, 3, 1))
        x_proj = x_proj.permute(0, 3, 1, 2)
        
        for st_block in self.st_blocks:
            x_proj = st_block(x_proj, adj)
        
        encoder_output = x_proj[:, :, -1, :].permute(0, 2, 1)
        
        encoder_output = self.external_fusion(encoder_output, external_features)
        
        encoder_output = self.output_proj(encoder_output)
        
        output = self.decoder(encoder_output, teacher_forcing_ratio, targets)
        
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


def create_stgcn_model(config_dict=None):
    """
    创建ST-GCN模型
    
    Args:
        config_dict: 模型配置字典
    
    Returns:
        模型实例
    """
    from config import NUM_STATIONS, NUM_FEATURES, PREDICTION_LENGTH
    
    if config_dict is None:
        from config import STGCN_CONFIG
        config_dict = STGCN_CONFIG
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    external_dim = config_dict.get('in_channels', NUM_FEATURES) - 2
    
    model = STGCN(
        num_nodes=config_dict.get('num_nodes', NUM_STATIONS),
        in_channels=config_dict.get('in_channels', NUM_FEATURES),
        out_channels=config_dict.get('out_channels', 2),
        hidden_channels=config_dict.get('hidden_channels', [64, 64, 128]),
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
    
    model = create_stgcn_model()
    print(f"模型设备: {DEVICE}")
    print(f"输入形状: {x.shape}")
    print(f"邻接矩阵形状: {adj.shape}")
    
    output = model(x, adj)
    print(f"输出形状: {output.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
