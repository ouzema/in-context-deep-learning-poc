"""
Target N-Layer Neural Network
This is the network that will be trained via In-Context Learning
Based on Definition 1 from the paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TargetNetwork(nn.Module):
    """
    N-Layer feedforward neural network with ReLU activations.
    This is the model that the transformer will learn to train via ICL.
    
    Args:
        input_dim: Input dimension (d)
        hidden_dim: Hidden layer width (K)
        output_dim: Output dimension
        num_layers: Number of layers (N)
    """
    
    def __init__(self, input_dim=10, hidden_dim=20, output_dim=1, num_layers=3):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        # Build layers
        self.layers = nn.ModuleList()
        
        # First layer: input_dim -> hidden_dim
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        
        # Hidden layers: hidden_dim -> hidden_dim
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        # Output layer: hidden_dim -> output_dim
        self.layers.append(nn.Linear(hidden_dim, output_dim))
        
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        # Pass through all layers with ReLU activation
        for i, layer in enumerate(self.layers[:-1]):
            x = F.relu(layer(x))
        
        # Output layer (no activation)
        x = self.layers[-1](x)
        
        return x
    
    def get_intermediate_outputs(self, x):
        """
        Get outputs from each layer (useful for visualizing ICL)
        
        Returns:
            List of tensors, one for each layer output
        """
        outputs = []
        
        for i, layer in enumerate(self.layers[:-1]):
            x = F.relu(layer(x))
            outputs.append(x.detach())
        
        # Output layer
        x = self.layers[-1](x)
        outputs.append(x.detach())
        
        return outputs
    
    def get_parameters_vector(self):
        """
        Get all parameters as a flat vector
        Useful for computing parameter updates
        
        Returns:
            Flattened parameter vector
        """
        params = []
        for layer in self.layers:
            params.append(layer.weight.data.flatten())
            if layer.bias is not None:
                params.append(layer.bias.data.flatten())
        
        return torch.cat(params)
    
    def set_parameters_vector(self, param_vector):
        """
        Set parameters from a flat vector
        
        Args:
            param_vector: Flattened parameter vector
        """
        idx = 0
        for layer in self.layers:
            # Set weights
            weight_numel = layer.weight.numel()
            layer.weight.data = param_vector[idx:idx+weight_numel].view_as(layer.weight)
            idx += weight_numel
            
            # Set bias
            if layer.bias is not None:
                bias_numel = layer.bias.numel()
                layer.bias.data = param_vector[idx:idx+bias_numel].view_as(layer.bias)
                idx += bias_numel
    
    def compute_gradients(self, x, y, loss_fn=nn.MSELoss()):
        """
        Compute gradients for given input-output pairs
        
        Args:
            x: Input tensor
            y: Target tensor
            loss_fn: Loss function
            
        Returns:
            Gradient vector
        """
        self.zero_grad()
        
        # Forward pass
        y_pred = self(x)
        
        # Compute loss
        loss = loss_fn(y_pred, y)
        
        # Backward pass
        loss.backward()
        
        # Collect gradients
        grads = []
        for layer in self.layers:
            if layer.weight.grad is not None:
                grads.append(layer.weight.grad.flatten())
            if layer.bias is not None and layer.bias.grad is not None:
                grads.append(layer.bias.grad.flatten())
        
        return torch.cat(grads) if grads else torch.zeros_like(self.get_parameters_vector())


class TargetNetworkEnsemble:
    """
    Manages multiple target networks with different initializations
    Used for generating diverse training data for ICL
    """
    
    def __init__(self, num_networks=10, **network_kwargs):
        self.networks = [
            TargetNetwork(**network_kwargs) 
            for _ in range(num_networks)
        ]
    
    def sample_network(self):
        """Randomly sample a network from the ensemble"""
        import random
        return random.choice(self.networks)
    
    def reset_all(self):
        """Re-initialize all networks with random weights"""
        for net in self.networks:
            def init_weights(m):
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            
            net.apply(init_weights)
