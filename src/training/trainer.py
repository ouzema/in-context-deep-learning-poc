"""
Training utilities for ICL transformer
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np


class ICLTrainer:
    """
    Trainer for ICL Transformer
    Learns to simulate gradient descent through in-context learning
    """
    
    def __init__(
        self,
        icl_model,
        target_network_class,
        target_network_params,
        device='cpu',
        learning_rate=1e-4
    ):
        self.icl_model = icl_model.to(device)
        self.target_network_class = target_network_class
        self.target_network_params = target_network_params
        self.device = device
        
        # Optimizer for ICL transformer
        self.optimizer = optim.Adam(
            self.icl_model.parameters(),
            lr=learning_rate
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # History tracking
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, dataloader):
        """Train for one epoch"""
        self.icl_model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(dataloader, desc="Training"):
            # Move batch to device
            context_x = batch['context_x'].to(self.device)
            context_y = batch['context_y'].to(self.device)
            query_x = batch['query_x'].to(self.device)
            query_y = batch['query_y'].to(self.device)
            
            # ICL forward pass
            predicted_params = self.icl_model(
                context_x,
                context_y,
                query_x
            )
            
            # Create target network and set true parameters
            target_net = self.target_network_class(
                **self.target_network_params
            ).to(self.device)
            
            # Get true parameters from batch
            true_params = batch['network_params'].to(self.device)
            
            # Compute loss: difference between predicted and true parameters
            loss = self.criterion(predicted_params, true_params)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.icl_model.parameters(),
                max_norm=1.0
            )
            
            self.optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self, dataloader):
        """Validate model"""
        self.icl_model.eval()
        epoch_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                context_x = batch['context_x'].to(self.device)
                context_y = batch['context_y'].to(self.device)
                query_x = batch['query_x'].to(self.device)
                
                predicted_params = self.icl_model(
                    context_x,
                    context_y,
                    query_x
                )
                
                true_params = batch['network_params'].to(self.device)
                loss = self.criterion(predicted_params, true_params)
                
                epoch_loss += loss.item()
                num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self, train_loader, val_loader, num_epochs):
        """Full training loop"""
        print(f"Training ICL Transformer for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val Loss: {val_loss:.6f}")
        
        return self.train_losses, self.val_losses


class StandardGDTrainer:
    """
    Standard gradient descent trainer for comparison
    """
    
    def __init__(
        self,
        target_network,
        device='cpu',
        learning_rate=0.01
    ):
        self.model = target_network.to(device)
        self.device = device
        
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=learning_rate
        )
        
        self.criterion = nn.MSELoss()
        self.losses = []
    
    def train_step(self, x, y):
        """Single training step"""
        self.model.train()
        
        # Forward pass
        y_pred = self.model(x)
        loss = self.criterion(y_pred, y)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def train(self, x, y, num_steps):
        """Train for multiple steps"""
        print(f"Training with Standard GD for {num_steps} steps...")
        
        for step in range(num_steps):
            loss = self.train_step(x, y)
            self.losses.append(loss)
            
            if (step + 1) % 10 == 0:
                print(f"Step {step+1}/{num_steps}, Loss: {loss:.6f}")
        
        return self.losses


def compare_icl_vs_standard_gd(
    icl_model,
    target_network_class,
    target_network_params,
    context_x,
    context_y,
    num_gd_steps=50,
    device='cpu'
):
    """
    Compare ICL-based training vs standard gradient descent
    
    Returns:
        Dictionary with losses and parameters for both methods
    """
    # ICL method
    icl_model.eval()
    query_x = context_x[:1].unsqueeze(0)
    
    with torch.no_grad():
        icl_param_trajectory = icl_model.simulate_gradient_descent(
            context_x.unsqueeze(0),
            context_y.unsqueeze(0),
            num_steps=num_gd_steps
        )
    
    # Standard GD method
    standard_net = target_network_class(**target_network_params).to(device)
    standard_trainer = StandardGDTrainer(standard_net, device=device)
    standard_losses = standard_trainer.train(context_x, context_y, num_gd_steps)
    
    return {
        'icl_params': icl_param_trajectory,
        'standard_losses': standard_losses,
        'standard_params': [
            standard_net.get_parameters_vector().clone()
        ]
    }
