"""
Experiments script for ICL Deep Learning POC
Run from command line to train and evaluate models
"""

import argparse
import torch
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.target_network import TargetNetwork
from models.icl_transformer import ICLTransformer
from data.dataset import ICLDataset, create_icl_dataloader
from training.trainer import ICLTrainer, compare_icl_vs_standard_gd

import matplotlib.pyplot as plt


def train_icl_transformer(args):
    """Train ICL transformer"""
    print("="*60)
    print("Training ICL Transformer")
    print("="*60)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() and args.cuda else 'cpu'
    print(f"Using device: {device}")
    
    # Target network parameters
    target_params = {
        'input_dim': args.input_dim,
        'hidden_dim': args.hidden_dim,
        'output_dim': args.output_dim,
        'num_layers': args.num_layers
    }
    
    # Create ICL transformer
    icl_model = ICLTransformer(
        target_net_params=target_params,
        d_model=args.d_model,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads
    )
    
    print(f"\nICL Transformer: {sum(p.numel() for p in icl_model.parameters())} params")
    
    # Create dataloaders
    train_loader = create_icl_dataloader(
        ICLDataset,
        TargetNetwork,
        target_params,
        batch_size=args.batch_size,
        num_samples=args.num_train_samples,
        context_size=args.context_size,
        input_distribution=args.data_dist
    )
    
    val_loader = create_icl_dataloader(
        ICLDataset,
        TargetNetwork,
        target_params,
        batch_size=args.batch_size,
        num_samples=args.num_val_samples,
        context_size=args.context_size,
        input_distribution=args.data_dist
    )
    
    # Create trainer
    trainer = ICLTrainer(
        icl_model,
        TargetNetwork,
        target_params,
        device=device,
        learning_rate=args.learning_rate
    )
    
    # Train
    train_losses, val_losses = trainer.train(
        train_loader,
        val_loader,
        num_epochs=args.num_epochs
    )
    
    # Save model
    if args.save_model:
        torch.save(icl_model.state_dict(), args.model_path)
        print(f"\nModel saved to {args.model_path}")
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('ICL Transformer Training')
    plt.legend()
    plt.grid(True)
    plt.savefig('icl_training.png')
    print("Training plot saved to icl_training.png")


def compare_methods(args):
    """Compare ICL vs Standard GD"""
    print("="*60)
    print("Comparing ICL vs Standard Gradient Descent")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() and args.cuda else 'cpu'
    
    target_params = {
        'input_dim': args.input_dim,
        'hidden_dim': args.hidden_dim,
        'output_dim': args.output_dim,
        'num_layers': args.num_layers
    }
    
    # Create models
    icl_model = ICLTransformer(
        target_net_params=target_params,
        d_model=args.d_model,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads
    ).to(device)
    
    # Generate test data
    target_net = TargetNetwork(**target_params)
    context_x = torch.randn(args.context_size, args.input_dim)
    
    with torch.no_grad():
        context_y = target_net(context_x)
    
    # Run comparison
    results = compare_icl_vs_standard_gd(
        icl_model,
        TargetNetwork,
        target_params,
        context_x.to(device),
        context_y.to(device),
        num_gd_steps=args.num_gd_steps,
        device=device
    )
    
    # Plot comparison
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(results['standard_losses'], label='Standard GD')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.title('Standard GD Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    # Plot ICL parameter evolution (simplified)
    if results['icl_params']:
        param_norms = [p.norm().item() for p in results['icl_params']]
        plt.plot(param_norms, label='ICL Param Norm')
        plt.xlabel('Step')
        plt.ylabel('Parameter Norm')
        plt.title('ICL Parameter Evolution')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('comparison.png')
    print("Comparison plot saved to comparison.png")


def main():
    parser = argparse.ArgumentParser(
        description='In-Context Deep Learning Experiments'
    )
    
    # Mode
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'compare', 'eval'],
        default='train',
        help='Experiment mode'
    )
    
    # Target network config
    parser.add_argument('--input_dim', type=int, default=10)
    parser.add_argument('--hidden_dim', type=int, default=20)
    parser.add_argument('--output_dim', type=int, default=1)
    parser.add_argument('--num_layers', type=int, default=3)
    
    # ICL transformer config
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_blocks', type=int, default=3)
    parser.add_argument('--num_heads', type=int, default=4)
    
    # Training config
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--context_size', type=int, default=20)
    parser.add_argument('--num_gd_steps', type=int, default=50)
    
    # Data config
    parser.add_argument('--num_train_samples', type=int, default=5000)
    parser.add_argument('--num_val_samples', type=int, default=1000)
    parser.add_argument(
        '--data_dist',
        type=str,
        default='gaussian',
        choices=['gaussian', 'uniform', 'gaussian_mixture']
    )
    
    # Other
    parser.add_argument('--cuda', action='store_true', default=False)
    parser.add_argument('--save_model', action='store_true', default=False)
    parser.add_argument('--model_path', type=str, default='icl_model.pt')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    
    # Run experiment
    if args.mode == 'train':
        train_icl_transformer(args)
    elif args.mode == 'compare':
        compare_methods(args)
    else:
        print("Evaluation mode not yet implemented")


if __name__ == '__main__':
    main()
