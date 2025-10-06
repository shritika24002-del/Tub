import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math

class PositionalEncoding(nn.Module):
    """
    Positional encoding for temporal sequences.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class PhysicsConstraintLayer(nn.Module):
    """
    Physics-informed constraint layer that enforces power curve relationships.
    """
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Power curve approximation network
        self.power_curve_net = nn.Sequential(
            nn.Linear(1, hidden_dim),  # Wind speed input
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Power output
        )
        
        # Physics constraint weights
        self.constraint_weights = nn.Parameter(torch.ones(3) * 0.1)  # [cut_in, rated, cut_out]
        
    def forward(self, wind_speed: torch.Tensor, predicted_power: torch.Tensor, 
                turbine_specs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply physics constraints to power predictions.
        """
        batch_size = wind_speed.size(0)
        
        # Extract turbine specifications (rotor diameter assumed to be in specs)
        rotor_diameter = turbine_specs[:, 1] if turbine_specs.size(1) > 1 else torch.ones(batch_size)
        
        # Physical power curve constraints
        cut_in_speed = 3.0
        rated_speed = 12.0
        cut_out_speed = 25.0
        
        # Create physics-based power curve
        theoretical_power = self.power_curve_net(wind_speed.unsqueeze(-1)).squeeze(-1)
        
        # Apply cut-in constraint
        cut_in_mask = wind_speed < cut_in_speed
        constrained_power = predicted_power.clone()
        constrained_power[cut_in_mask] = constrained_power[cut_in_mask] * self.constraint_weights[0]
        
        # Apply cut-out constraint
        cut_out_mask = wind_speed > cut_out_speed
        constrained_power[cut_out_mask] = constrained_power[cut_out_mask] * self.constraint_weights[2]
        
        # Apply rated power constraint
        rotor_area = np.pi * (rotor_diameter / 2) ** 2
        max_power = 0.5 * 1.225 * rotor_area * (wind_speed ** 3) * 0.4  # Cp_max ≈ 0.4
        constrained_power = torch.min(constrained_power, max_power)
        
        # Ensure non-negative power
        constrained_power = F.relu(constrained_power)
        
        # Physics loss (deviation from theoretical curve)
        physics_loss = F.mse_loss(constrained_power, theoretical_power.detach())
        
        return constrained_power, physics_loss

class TemporalEncoder(nn.Module):
    """
    LSTM-based temporal encoder for time series features.
    """
    def __init__(self, feature_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(feature_dim, dropout)
        
        # Attention mechanism for temporal features
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, temporal_features: torch.Tensor) -> torch.Tensor:
        """
        Encode temporal features.
        temporal_features: [batch_size, sequence_length, feature_dim]
        """
        batch_size, seq_len, _ = temporal_features.shape
        
        # Apply positional encoding
        temporal_features = self.pos_encoding(temporal_features.transpose(0, 1)).transpose(0, 1)
        
        # LSTM encoding
        lstm_output, (hidden, cell) = self.lstm(temporal_features)
        
        # Self-attention on LSTM output
        attn_output, _ = self.temporal_attention(lstm_output, lstm_output, lstm_output)
        
        # Residual connection and normalization
        output = self.layer_norm(lstm_output + attn_output)
        
        # Use the last time step output
        final_output = output[:, -1, :]  # [batch_size, hidden_dim]
        
        return final_output

class TurbineGNNLayer(nn.Module):
    """
    Custom Graph Neural Network layer for spatial relationships between turbines.
    Implements a simplified GCN/GAT without torch_geometric dependency.
    """
    def __init__(self, input_dim: int, hidden_dim: int, use_attention: bool = True, 
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.use_attention = use_attention
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        
        if use_attention:
            # Multi-head graph attention
            self.head_dim = hidden_dim // num_heads
            self.attention_weights = nn.ModuleList([
                nn.Linear(input_dim, self.head_dim) for _ in range(num_heads)
            ])
            self.attention_scores = nn.ModuleList([
                nn.Linear(2 * self.head_dim, 1) for _ in range(num_heads)
            ])
        else:
            # Simple graph convolution
            self.weight = nn.Linear(input_dim, hidden_dim)
        
        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through custom GNN layer.
        x: [num_nodes, input_dim]
        edge_index: [2, num_edges]
        """
        num_nodes = x.size(0)
        
        if self.use_attention:
            # Multi-head attention aggregation
            head_outputs = []
            for head_idx in range(self.num_heads):
                # Transform features
                x_transformed = self.attention_weights[head_idx](x)
                
                # Compute attention scores for edges
                edge_features = torch.cat([
                    x_transformed[edge_index[0]],
                    x_transformed[edge_index[1]]
                ], dim=1)
                attention_scores = F.leaky_relu(self.attention_scores[head_idx](edge_features))
                attention_scores = F.softmax(attention_scores.view(-1, num_nodes), dim=0).view(-1, 1)
                
                # Aggregate neighbor features
                aggregated = torch.zeros(num_nodes, self.head_dim, device=x.device)
                for i in range(edge_index.size(1)):
                    src, dst = edge_index[0, i], edge_index[1, i]
                    aggregated[dst] += attention_scores[i] * x_transformed[src]
                
                head_outputs.append(aggregated)
            
            x = torch.cat(head_outputs, dim=1)
        else:
            # Simple graph convolution
            x_transformed = self.weight(x)
            
            # Aggregate neighbor features (mean aggregation)
            aggregated = torch.zeros_like(x_transformed)
            degree = torch.zeros(num_nodes, device=x.device)
            
            for i in range(edge_index.size(1)):
                src, dst = edge_index[0, i], edge_index[1, i]
                aggregated[dst] += x_transformed[src]
                degree[dst] += 1
            
            # Normalize by degree
            degree = degree.clamp(min=1).unsqueeze(1)
            x = aggregated / degree
        
        # Batch normalization
        x = self.batch_norm(x)
        
        # Activation and dropout
        x = F.relu(x)
        x = self.dropout(x)
        
        return x

class PhysicsInformedTurbineGNN(nn.Module):
    """
    Complete Physics-Informed Graph Neural Network for turbine power forecasting.
    """
    def __init__(self, wrf_feature_dim: int, scada_feature_dim: int, turbine_feature_dim: int,
                 hidden_dim: int = 128, num_gnn_layers: int = 3, lstm_hidden_dim: int = 64,
                 num_lstm_layers: int = 2, use_attention: bool = True, attention_heads: int = 4,
                 dropout: float = 0.1, sequence_length: int = 6):
        super().__init__()
        
        self.wrf_feature_dim = wrf_feature_dim
        self.scada_feature_dim = scada_feature_dim
        self.turbine_feature_dim = turbine_feature_dim
        self.hidden_dim = hidden_dim
        self.num_gnn_layers = num_gnn_layers
        self.use_attention = use_attention
        self.sequence_length = sequence_length
        
        # Feature embedding layers
        self.wrf_embedding = nn.Linear(wrf_feature_dim, hidden_dim)
        self.turbine_embedding = nn.Linear(turbine_feature_dim, hidden_dim)
        
        if scada_feature_dim is not None and scada_feature_dim > 0:
            self.scada_embedding = nn.Linear(scada_feature_dim, hidden_dim)
            self.has_scada = True
        else:
            self.has_scada = False
        
        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(
            feature_dim=wrf_feature_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=num_lstm_layers,
            dropout=dropout
        )
        
        # Graph Neural Network layers
        self.gnn_layers = nn.ModuleList()
        
        # First GNN layer
        input_dim = hidden_dim * (3 if self.has_scada else 2) + lstm_hidden_dim
        self.gnn_layers.append(
            TurbineGNNLayer(input_dim, hidden_dim, use_attention, attention_heads, dropout)
        )
        
        # Additional GNN layers
        for _ in range(num_gnn_layers - 1):
            self.gnn_layers.append(
                TurbineGNNLayer(hidden_dim, hidden_dim, use_attention, attention_heads, dropout)
            )
        
        # Physics constraint layer
        self.physics_constraint = PhysicsConstraintLayer(hidden_dim, hidden_dim // 2)
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    torch.nn.init.orthogonal_(param)
                elif 'bias' in name:
                    torch.nn.init.zeros_(param)
    
    def forward(self, batch_data: Dict) -> Dict:
        """
        Forward pass through the entire model.
        """
        wrf_features = batch_data['wrf_features']
        turbine_features = batch_data['turbine_features']
        edge_index = batch_data['edge_index']
        
        batch_size = wrf_features.size(0)
        
        # Handle temporal sequence
        if len(wrf_features.shape) == 3:  # [batch, sequence, features]
            temporal_encoding = self.temporal_encoder(wrf_features)
            # Use current time step for other features
            wrf_current = wrf_features[:, -1, :]  # Last time step
        else:
            # Single time step
            wrf_current = wrf_features
            # Create dummy temporal encoding
            temporal_encoding = torch.zeros(batch_size, self.temporal_encoder.hidden_dim, 
                                          device=wrf_features.device)
        
        # Feature embeddings
        wrf_embedded = self.wrf_embedding(wrf_current)
        turbine_embedded = self.turbine_embedding(turbine_features)
        
        # Combine features
        node_features = [wrf_embedded, turbine_embedded, temporal_encoding]
        
        # Add SCADA features if available (training mode)
        if self.has_scada and 'scada_features' in batch_data and batch_data['scada_features'] is not None:
            scada_features = batch_data['scada_features']
            scada_embedded = self.scada_embedding(scada_features)
            node_features.append(scada_embedded)
        
        # Concatenate all features
        x = torch.cat(node_features, dim=-1)
        
        # Graph Neural Network layers
        for gnn_layer in self.gnn_layers:
            x_new = gnn_layer(x, edge_index)
            x = x + x_new if x.size(-1) == x_new.size(-1) else x_new  # Residual connection if dimensions match
        
        # Initial power prediction
        power_pred = self.output_layers(x).squeeze(-1)
        
        # Extract wind speed for physics constraints
        wind_speed = wrf_current[:, 0] if wrf_current.size(1) > 0 else torch.zeros(batch_size)
        
        # Apply physics constraints
        constrained_power, physics_loss = self.physics_constraint(
            wind_speed, power_pred, turbine_features
        )
        
        return {
            'power_prediction': constrained_power,
            'raw_prediction': power_pred,
            'physics_loss': physics_loss,
            'node_embeddings': x
        }
    
    def predict(self, data: Dict, device: str = 'cpu') -> np.ndarray:
        """
        Generate predictions for inference (test mode with only WRF data).
        """
        self.eval()
        predictions = []
        
        with torch.no_grad():
            # Convert data to tensors
            wrf_tensor = torch.FloatTensor(data['wrf_features']).to(device)
            turbine_tensor = torch.FloatTensor(data['turbine_features']).to(device)
            edge_index_tensor = data['edge_index'].to(device)
            
            # Create batch data (without SCADA for inference)
            batch_data = {
                'wrf_features': wrf_tensor,
                'turbine_features': turbine_tensor,
                'edge_index': edge_index_tensor
            }
            
            # Forward pass
            output = self.forward(batch_data)
            predictions = output['power_prediction'].cpu().numpy()
        
        return predictions
    
    def get_attention_weights(self, batch_data: Dict) -> Dict:
        """
        Extract attention weights for interpretability.
        """
        attention_weights = {}
        
        # Temporal attention weights
        if hasattr(self.temporal_encoder, 'temporal_attention'):
            # This would require modifying the temporal encoder to return attention weights
            pass
        
        # Graph attention weights
        for i, layer in enumerate(self.gnn_layers):
            if hasattr(layer.conv, 'attention'):
                attention_weights[f'gnn_layer_{i}'] = layer.conv.attention
        
        return attention_weights
