"""
Simplified ICL Transformer
A practical implementation based on the paper's construction
Scaled down for educational purposes and GPU constraints
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ReLUAttention(nn.Module):
    """
    ReLU-based attention layer as described in the paper (Definition 7)
    Uses ReLU activation instead of Softmax for theoretical tractability
    """
    
    def __init__(self, d_model, num_heads=4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # Query, Key, Value projections for each head
        self.q_proj = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False) 
            for _ in range(num_heads)
        ])
        self.k_proj = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False) 
            for _ in range(num_heads)
        ])
        self.v_proj = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False) 
            for _ in range(num_heads)
        ])
        
    def forward(self, x):
        """
        Args:
            x: Input sequence of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        
        # Output accumulator
        output = torch.zeros_like(x)
        
        # Process each head
        for h in range(self.num_heads):
            Q = self.q_proj[h](x)  # (batch, seq_len, d_model)
            K = self.k_proj[h](x)  # (batch, seq_len, d_model)
            V = self.v_proj[h](x)  # (batch, seq_len, d_model)
            
            # Compute attention scores with ReLU
            # scores[i,j] = ReLU(<Q[i], K[j]>)
            scores = torch.einsum('bqd,bkd->bqk', Q, K)  # (batch, seq_len, seq_len)
            scores = F.relu(scores)
            
            # Normalize by sequence length (as in paper)
            scores = scores / seq_len
            
            # Apply attention to values
            attn_output = torch.einsum('bqk,bkd->bqd', scores, V)
            output = output + attn_output
        
        # Residual connection
        return x + output


class MLPLayer(nn.Module):
    """
    MLP layer as described in the paper (Definition 8)
    """
    
    def __init__(self, d_model, d_ff=None):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        
    def forward(self, x):
        """
        Args:
            x: Input of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output of shape (batch_size, seq_len, d_model)
        """
        # Residual connection with ReLU activation
        return x + self.fc2(F.relu(self.fc1(x)))


class ElementWiseMultiplicationLayer(nn.Module):
    """
    Element-wise multiplication layer (Definition 6 from paper)
    Enables computation of Hadamard products needed for gradient computation
    """
    
    def __init__(self, d_model, num_heads=2):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        
        # Q, K, V for element-wise operations
        self.q_proj = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False) 
            for _ in range(num_heads)
        ])
        self.k_proj = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False) 
            for _ in range(num_heads)
        ])
        self.v_proj = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False) 
            for _ in range(num_heads)
        ])
    
    def forward(self, x):
        """
        Computes element-wise products via diagonal attention
        
        Args:
            x: Input of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output of shape (batch_size, seq_len, d_model)
        """
        output = torch.zeros_like(x)
        
        for h in range(self.num_heads):
            Q = self.q_proj[h](x)
            K = self.k_proj[h](x)
            V = self.v_proj[h](x)
            
            # Diagonal attention: only attend to self
            # γ(Q^T K) extracts diagonal
            diag_scores = (Q * K).sum(dim=-1, keepdim=True)  # (batch, seq_len, 1)
            
            # Element-wise multiplication
            output = output + diag_scores * V
        
        return x + output


class TransformerBlock(nn.Module):
    """
    Single transformer block combining attention and MLP
    """
    
    def __init__(self, d_model, num_heads=4, d_ff=None):
        super().__init__()
        self.attention = ReLUAttention(d_model, num_heads)
        self.mlp = MLPLayer(d_model, d_ff)
    
    def forward(self, x):
        x = self.attention(x)
        x = self.mlp(x)
        return x


class ICLTransformer(nn.Module):
    """
    In-Context Learning Transformer for simulating gradient descent
    
    Based on Theorem 1: Uses (2N+4)L layers to simulate L gradient descent 
    steps on an N-layer neural network
    
    Simplified version for practical implementation
    """
    
    def __init__(
        self, 
        target_net_params,
        d_model=256,
        num_blocks=3,  # Simplified: fewer blocks than (2N+4)L
        num_heads=4,
        num_ewml_layers=2,
        d_ff=None
    ):
        super().__init__()
        
        self.d_model = d_model
        self.target_net_params = target_net_params
        
        # Input embedding: convert (x, y, w) tuples to d_model dimensional vectors
        # Format: [x; y; w; position_encoding]
        input_size = (
            target_net_params['input_dim'] +  # x
            target_net_params['output_dim'] +  # y
            self._estimate_param_size() +  # w (network parameters)
            2  # position indicators
        )
        
        self.input_projection = nn.Linear(input_size, d_model)
        self.output_projection = nn.Linear(d_model, self._estimate_param_size())
        
        # Build transformer blocks
        # Each "meta-block" approximates one GD step
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            # Transformer layers (approximate N+2 layers from paper)
            block_layers = nn.ModuleList([
                TransformerBlock(d_model, num_heads, d_ff)
                for _ in range(2)  # Simplified
            ])
            
            # Element-wise multiplication layers (approximate N layers from paper)
            ewml_layers = nn.ModuleList([
                ElementWiseMultiplicationLayer(d_model, num_heads=2)
                for _ in range(num_ewml_layers)
            ])
            
            # Gradient descent layer
            gd_layer = MLPLayer(d_model, d_ff)
            
            self.blocks.append(nn.ModuleDict({
                'transformers': block_layers,
                'ewml': ewml_layers,
                'gd': gd_layer
            }))
    
    def _estimate_param_size(self):
        """Estimate the parameter size of target network"""
        params = self.target_net_params
        size = 0
        
        # First layer
        size += params['input_dim'] * params['hidden_dim'] + params['hidden_dim']
        
        # Hidden layers
        for _ in range(params['num_layers'] - 2):
            size += params['hidden_dim'] * params['hidden_dim'] + params['hidden_dim']
        
        # Output layer
        size += params['hidden_dim'] * params['output_dim'] + params['output_dim']
        
        return size
    
    def forward(self, context_x, context_y, query_x, initial_params=None):
        """
        Perform in-context learning to predict parameters for query input
        
        Args:
            context_x: Context inputs (batch_size, n_context, input_dim)
            context_y: Context outputs (batch_size, n_context, output_dim)
            query_x: Query input (batch_size, 1, input_dim)
            initial_params: Initial parameters (batch_size, param_dim) or None
            
        Returns:
            predicted_params: Parameters after simulated gradient descent
        """
        batch_size, n_context, _ = context_x.shape
        device = context_x.device
        
        # Initialize parameters if not provided
        if initial_params is None:
            initial_params = torch.zeros(
                batch_size, 
                self._estimate_param_size(),
                device=device
            )
        
        # Create sequence: [context_pairs; query]
        # Each token: [x; y; w; is_context; position]
        seq_len = n_context + 1
        
        # Build input sequence
        sequence = []
        
        # Context examples
        for i in range(n_context):
            x_i = context_x[:, i, :]  # (batch, input_dim)
            y_i = context_y[:, i, :]  # (batch, output_dim)
            w_i = initial_params  # Same params for all context
            pos = torch.full((batch_size, 2), i / n_context, device=device)
            
            token = torch.cat([x_i, y_i, w_i, pos], dim=1)
            sequence.append(token)
        
        # Query example (y is placeholder, will be predicted)
        x_q = query_x[:, 0, :]
        y_q = torch.zeros(batch_size, self.target_net_params['output_dim'], device=device)
        w_q = initial_params
        pos_q = torch.ones(batch_size, 2, device=device)
        
        query_token = torch.cat([x_q, y_q, w_q, pos_q], dim=1)
        sequence.append(query_token)
        
        # Stack into sequence: (batch, seq_len, input_size)
        x = torch.stack(sequence, dim=1)
        
        # Project to d_model
        x = self.input_projection(x)  # (batch, seq_len, d_model)
        
        # Pass through transformer blocks (simulating gradient descent)
        for block in self.blocks:
            # Transformer layers (forward propagation approximation)
            for tf_layer in block['transformers']:
                x = tf_layer(x)
            
            # Element-wise multiplication layers (gradient computation)
            for ewml in block['ewml']:
                x = ewml(x)
            
            # Gradient descent step
            x = block['gd'](x)
        
        # Extract query token (last token)
        query_output = x[:, -1, :]  # (batch, d_model)
        
        # Project to parameter space
        predicted_params = self.output_projection(query_output)
        
        return predicted_params
    
    def simulate_gradient_descent(self, context_x, context_y, num_steps=5):
        """
        Simulate multiple gradient descent steps through forward passes
        
        Returns:
            List of parameter vectors, one for each step
        """
        batch_size = context_x.shape[0]
        device = context_x.device
        
        param_trajectory = []
        current_params = torch.zeros(
            batch_size,
            self._estimate_param_size(),
            device=device
        )
        
        # Dummy query for parameter updates
        query_x = context_x[:, :1, :]
        
        for step in range(num_steps):
            # Each forward pass simulates one gradient descent step
            current_params = self.forward(
                context_x, 
                context_y, 
                query_x,
                initial_params=current_params
            )
            param_trajectory.append(current_params.detach())
        
        return param_trajectory
