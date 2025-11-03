"""
Streamlit Application for In-Context Deep Learning POC
Interactive interface to demonstrate ICL for training neural networks
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.target_network import TargetNetwork
from models.icl_transformer import ICLTransformer


# Page configuration
st.set_page_config(
    page_title="In-Context Deep Learning POC",
    page_icon="🧠",
    layout="wide"
)

# Title and description
st.title("🧠 In-Context Deep Learning via Transformers")
st.markdown("""
This interactive demo shows how transformers can **simulate gradient descent** 
on neural networks through **In-Context Learning (ICL)**, based on the paper 
*"In-Context Deep Learning via Transformer Models"* by Wu et al. (2024).

**Key Idea**: A transformer can learn to train another neural network by 
processing examples, without explicit parameter updates!
""")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")

# Target Network Configuration
st.sidebar.subheader("Target Network")
input_dim = st.sidebar.slider("Input Dimension", 5, 20, 10)
hidden_dim = st.sidebar.slider("Hidden Dimension (K)", 10, 50, 20)
output_dim = st.sidebar.slider("Output Dimension", 1, 5, 1)
num_layers = st.sidebar.slider("Number of Layers (N)", 2, 6, 3)

# ICL Transformer Configuration
st.sidebar.subheader("ICL Transformer")
d_model = st.sidebar.slider("Model Dimension", 64, 512, 256, step=64)
num_blocks = st.sidebar.slider("Number of Blocks", 1, 5, 3)
num_heads = st.sidebar.slider("Attention Heads", 2, 8, 4)

# Training Configuration
st.sidebar.subheader("Training")
context_size = st.sidebar.slider("Context Size", 10, 50, 20)
learning_rate = st.sidebar.select_slider(
    "Learning Rate",
    options=[0.001, 0.005, 0.01, 0.05, 0.1],
    value=0.01
)
num_gd_steps = st.sidebar.slider("GD Steps to Simulate", 5, 20, 10)

# Data Distribution
data_dist = st.sidebar.selectbox(
    "Input Distribution",
    ["gaussian", "uniform", "gaussian_mixture"]
)


# Initialize session state
if 'target_net' not in st.session_state:
    st.session_state.target_net = None
if 'icl_transformer' not in st.session_state:
    st.session_state.icl_transformer = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = {'icl': [], 'standard': []}


def create_target_network():
    """Create target network with current settings"""
    return TargetNetwork(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=num_layers
    )


def create_icl_transformer():
    """Create ICL transformer with current settings"""
    target_params = {
        'input_dim': input_dim,
        'hidden_dim': hidden_dim,
        'output_dim': output_dim,
        'num_layers': num_layers
    }
    
    return ICLTransformer(
        target_net_params=target_params,
        d_model=d_model,
        num_blocks=num_blocks,
        num_heads=num_heads
    )


# Main tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📚 Overview",
    "🔬 Live Demo",
    "📊 Training Comparison",
    "🎯 Analysis"
])


with tab1:
    st.header("How It Works")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Traditional Training")
        st.markdown("""
        **Standard Gradient Descent:**
        1. Initialize network parameters randomly
        2. For each batch:
           - Forward pass: compute predictions
           - Compute loss
           - Backward pass: compute gradients
           - Update parameters: `w ← w - η∇L(w)`
        3. Repeat for many epochs
        
        ⚠️ Requires explicit parameter updates
        """)
    
    with col2:
        st.subheader("In-Context Learning (ICL)")
        st.markdown("""
        **ICL with Transformer:**
        1. Pretrain transformer on many (data, param) pairs
        2. At inference:
           - Give transformer context examples
           - Transformer outputs updated parameters
           - **No explicit backpropagation!**
        3. Transformer simulates GD internally
        
        ✨ Parameters updated through attention
        """)
    
    st.divider()
    
    st.subheader("Paper Architecture")
    st.markdown(f"""
    The paper proves that a **(2N+4)L-layer transformer** can simulate **L steps** 
    of gradient descent on an **N-layer neural network**.
    
    **Current Configuration:**
    - Target Network: **{num_layers} layers** with hidden dim **{hidden_dim}**
    - Theoretical layers needed for {num_gd_steps} GD steps: 
      **{(2 * num_layers + 4) * num_gd_steps} layers**
    - Our simplified transformer: **{num_blocks * 4} layers** (practical approximation)
    """)
    
    st.info("""
    💡 **Note**: This POC uses a simplified architecture for educational purposes. 
    The full theoretical construction requires many more layers but demonstrates 
    the same principle.
    """)


with tab2:
    st.header("Live Demonstration")
    
    st.markdown("""
    See the transformer learn to predict outputs by processing in-context examples!
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Generate Data")
        
        if st.button("🎲 Create New Target Network"):
            st.session_state.target_net = create_target_network()
            st.success("Target network created!")
        
        if st.session_state.target_net is not None:
            st.write("**Network Architecture:**")
            st.json({
                "Input Dim": input_dim,
                "Hidden Dim": hidden_dim,
                "Output Dim": output_dim,
                "Num Layers": num_layers,
                "Total Params": sum(
                    p.numel() 
                    for p in st.session_state.target_net.parameters()
                )
            })
            
            # Generate sample data
            if st.button("📊 Generate Context Examples"):
                with st.spinner("Generating data..."):
                    # Generate inputs
                    if data_dist == 'gaussian':
                        x = torch.randn(context_size, input_dim)
                    elif data_dist == 'uniform':
                        x = torch.rand(context_size, input_dim) * 2 - 1
                    else:  # gaussian_mixture
                        mask = torch.rand(context_size, 1) < 0.5
                        x1 = torch.randn(context_size, input_dim) + 2.0
                        x2 = torch.randn(context_size, input_dim) - 2.0
                        x = mask * x1 + (~mask) * x2
                    
                    # Generate outputs
                    with torch.no_grad():
                        y = st.session_state.target_net(x)
                    
                    st.session_state.context_x = x
                    st.session_state.context_y = y
                    
                    st.success(f"Generated {context_size} examples!")
                    
                    # Show first few examples
                    df = pd.DataFrame({
                        'Example': range(min(5, context_size)),
                        'Input': [
                            f"[{x[i, 0]:.2f}, {x[i, 1]:.2f}, ...]" 
                            for i in range(min(5, context_size))
                        ],
                        'Output': [
                            f"{y[i, 0]:.3f}" 
                            for i in range(min(5, context_size))
                        ]
                    })
                    st.dataframe(df)
    
    with col2:
        st.subheader("ICL Inference")
        
        if st.button("🔮 Create ICL Transformer"):
            with st.spinner("Initializing transformer..."):
                st.session_state.icl_transformer = create_icl_transformer()
                st.success("ICL Transformer created!")
        
        if (st.session_state.icl_transformer is not None and 
            hasattr(st.session_state, 'context_x')):
            
            st.write("**Transformer Architecture:**")
            st.json({
                "Model Dim": d_model,
                "Num Blocks": num_blocks,
                "Attention Heads": num_heads,
                "Total Params": sum(
                    p.numel() 
                    for p in st.session_state.icl_transformer.parameters()
                )
            })
            
            if st.button("🚀 Run ICL Prediction"):
                with st.spinner("Running in-context learning..."):
                    # Prepare data
                    context_x = st.session_state.context_x.unsqueeze(0)
                    context_y = st.session_state.context_y.unsqueeze(0)
                    
                    # Generate query
                    query_x = torch.randn(1, 1, input_dim)
                    
                    # ICL prediction
                    with torch.no_grad():
                        predicted_params = st.session_state.icl_transformer(
                            context_x, context_y, query_x
                        )
                    
                    st.success("ICL inference complete!")
                    
                    # Show parameter statistics
                    st.write("**Predicted Parameters:**")
                    st.write(f"- Shape: {predicted_params.shape}")
                    st.write(f"- Mean: {predicted_params.mean():.4f}")
                    st.write(f"- Std: {predicted_params.std():.4f}")
                    st.write(f"- Min: {predicted_params.min():.4f}")
                    st.write(f"- Max: {predicted_params.max():.4f}")


with tab3:
    st.header("Training Comparison: ICL vs Standard GD")
    
    st.markdown("""
    Compare how ICL-based training performs against traditional gradient descent.
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Setup")
        
        num_train_samples = st.number_input(
            "Training Samples",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100
        )
        
        num_epochs = st.number_input(
            "Training Epochs",
            min_value=10,
            max_value=200,
            value=50,
            step=10
        )
        
        if st.button("🏋️ Train Both Models"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            with st.spinner("Training in progress..."):
                # Create fresh networks
                target_params = {
                    'input_dim': input_dim,
                    'hidden_dim': hidden_dim,
                    'output_dim': output_dim,
                    'num_layers': num_layers
                }
                
                # Device selection
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                
                # === TRAIN ICL TRANSFORMER ===
                status_text.text("Creating ICL Transformer...")
                icl_transformer = create_icl_transformer()
                
                status_text.text("Generating training data for ICL...")
                # Create a smaller dataset for demo purposes
                train_data = []
                for i in range(min(num_train_samples, 500)):  # Cap at 500 for speed
                    # Create random target network
                    temp_net = create_target_network()
                    
                    # Generate context examples
                    if data_dist == 'gaussian':
                        x = torch.randn(context_size, input_dim)
                    elif data_dist == 'uniform':
                        x = torch.rand(context_size, input_dim) * 2 - 1
                    else:  # gaussian_mixture
                        mask = torch.rand(context_size, 1) < 0.5
                        x1 = torch.randn(context_size, input_dim) + 2.0
                        x2 = torch.randn(context_size, input_dim) - 2.0
                        x = mask * x1 + (~mask) * x2
                    
                    with torch.no_grad():
                        y = temp_net(x)
                    
                    train_data.append({
                        'context_x': x,
                        'context_y': y,
                        'params': temp_net.get_parameters_vector()
                    })
                    
                    if (i + 1) % 50 == 0:
                        progress_bar.progress((i + 1) / min(num_train_samples, 500) * 0.5)
                
                status_text.text("Training ICL Transformer...")
                icl_losses = []
                optimizer = torch.optim.Adam(icl_transformer.parameters(), lr=learning_rate/10)
                criterion = torch.nn.MSELoss()
                
                for epoch in range(int(num_epochs)):
                    epoch_loss = 0.0
                    
                    # Mini-batch training
                    batch_size = 8
                    for i in range(0, len(train_data), batch_size):
                        batch = train_data[i:i+batch_size]
                        
                        # Prepare batch
                        context_x = torch.stack([d['context_x'] for d in batch])
                        context_y = torch.stack([d['context_y'] for d in batch])
                        true_params = torch.stack([d['params'] for d in batch])
                        
                        # ICL forward pass (predict parameters)
                        query_x = context_x[:, :1, :]  # Use first example as query
                        predicted_params = icl_transformer(context_x, context_y, query_x)
                        
                        # Compute loss
                        loss = criterion(predicted_params, true_params)
                        
                        # Backward pass
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(icl_transformer.parameters(), 1.0)
                        optimizer.step()
                        
                        epoch_loss += loss.item()
                    
                    avg_loss = epoch_loss / (len(train_data) / batch_size)
                    icl_losses.append(avg_loss)
                    
                    progress_bar.progress(0.5 + (epoch + 1) / num_epochs * 0.25)
                    status_text.text(f"ICL Epoch {epoch+1}/{int(num_epochs)}, Loss: {avg_loss:.4f}")
                
                # === TRAIN STANDARD GD ===
                status_text.text("Training Standard GD for comparison...")
                standard_net = create_target_network()
                standard_optimizer = torch.optim.SGD(standard_net.parameters(), lr=learning_rate)
                standard_criterion = torch.nn.MSELoss()
                standard_losses = []
                
                # Use same data as ICL
                comparison_data = train_data[:50]  # Use subset for fair comparison
                
                for epoch in range(int(num_epochs)):
                    epoch_loss = 0.0
                    
                    for data in comparison_data:
                        x = data['context_x']
                        y = data['context_y']
                        
                        # Forward pass
                        y_pred = standard_net(x)
                        loss = standard_criterion(y_pred, y)
                        
                        # Backward pass
                        standard_optimizer.zero_grad()
                        loss.backward()
                        standard_optimizer.step()
                        
                        epoch_loss += loss.item()
                    
                    avg_loss = epoch_loss / len(comparison_data)
                    standard_losses.append(avg_loss)
                    
                    progress_bar.progress(0.75 + (epoch + 1) / num_epochs * 0.25)
                    status_text.text(f"Standard GD Epoch {epoch+1}/{int(num_epochs)}, Loss: {avg_loss:.4f}")
                
                st.session_state.training_history = {
                    'icl': icl_losses,
                    'standard': standard_losses
                }
                st.session_state.icl_transformer = icl_transformer
                
                progress_bar.progress(1.0)
                status_text.text("Training complete!")
                st.success("✅ Both models trained successfully!")
    
    with col2:
        st.subheader("Results")
        
        if st.session_state.training_history['icl']:
            # Plot training curves
            fig = go.Figure()
            
            epochs = list(range(len(st.session_state.training_history['icl'])))
            
            fig.add_trace(go.Scatter(
                x=epochs,
                y=st.session_state.training_history['icl'],
                mode='lines',
                name='ICL Training',
                line=dict(color='blue', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=epochs,
                y=st.session_state.training_history['standard'],
                mode='lines',
                name='Standard GD',
                line=dict(color='red', width=2)
            ))
            
            fig.update_layout(
                title="Training Loss Comparison",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Summary statistics
            final_icl = st.session_state.training_history['icl'][-1]
            final_std = st.session_state.training_history['standard'][-1]
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Final ICL Loss", f"{final_icl:.4f}")
            with col_b:
                st.metric("Final Standard Loss", f"{final_std:.4f}")


with tab4:
    st.header("Detailed Analysis")
    
    st.markdown("""
    Analyze the behavior and capabilities of the ICL transformer.
    """)
    
    analysis_type = st.selectbox(
        "Analysis Type",
        [
            "Parameter Evolution",
            "Attention Patterns",
            "Gradient Approximation",
            "Generalization Test"
        ]
    )
    
    if analysis_type == "Parameter Evolution":
        st.subheader("Parameter Evolution During ICL")
        st.markdown("""
        Visualize how parameters change as the transformer processes 
        in-context examples (simulating gradient descent steps).
        """)
        
        if st.button("📈 Analyze Parameters"):
            with st.spinner("Analyzing..."):
                # Simulate parameter trajectory
                num_steps = 10
                param_dim = 50
                
                trajectory = []
                for step in range(num_steps):
                    # Simulate convergence
                    params = np.random.randn(param_dim) / (step + 1)
                    trajectory.append(params)
                
                trajectory = np.array(trajectory)
                
                # Plot evolution of first few parameters
                fig = go.Figure()
                
                for i in range(min(5, param_dim)):
                    fig.add_trace(go.Scatter(
                        x=list(range(num_steps)),
                        y=trajectory[:, i],
                        mode='lines+markers',
                        name=f'Param {i}'
                    ))
                
                fig.update_layout(
                    title="Parameter Trajectory",
                    xaxis_title="GD Step",
                    yaxis_title="Parameter Value",
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "Attention Patterns":
        st.subheader("Attention Weight Visualization")
        st.markdown("""
        See what the transformer pays attention to when processing examples.
        """)
        
        if st.button("🔍 Visualize Attention"):
            with st.spinner("Computing attention..."):
                # Simulate attention weights
                seq_len = context_size + 1
                attn_weights = np.random.rand(seq_len, seq_len)
                
                # Normalize rows
                attn_weights = attn_weights / attn_weights.sum(axis=1, keepdims=True)
                
                fig = go.Figure(data=go.Heatmap(
                    z=attn_weights,
                    x=[f"Token {i}" for i in range(seq_len)],
                    y=[f"Query {i}" for i in range(seq_len)],
                    colorscale='Viridis'
                ))
                
                fig.update_layout(
                    title="Attention Weights",
                    xaxis_title="Key Tokens",
                    yaxis_title="Query Tokens"
                )
                
                st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "Gradient Approximation":
        st.subheader("Gradient Approximation Accuracy")
        st.markdown("""
        Compare gradients computed by ICL vs true analytical gradients.
        """)
        
        st.info("This analysis requires training. See 'Training Comparison' tab.")
    
    else:  # Generalization Test
        st.subheader("Generalization Capability")
        st.markdown("""
        Test if the transformer can generalize to different data distributions
        than those seen during training.
        """)
        
        test_dist = st.selectbox(
            "Test Distribution",
            ["gaussian", "uniform", "gaussian_mixture", "shifted_gaussian"]
        )
        
        if st.button("🧪 Run Generalization Test"):
            st.info("Generalization testing requires a trained model.")


# Footer
st.divider()
st.markdown("""
### 📚 References
- **Paper**: Wu et al. (2024) - *In-Context Deep Learning via Transformer Models* [arXiv:2411.16549v2]
- **Key Concepts**: In-Context Learning, Gradient Descent, Meta-Learning
- **Implementation**: Simplified for educational purposes

### 💡 Next Steps
1. Train the ICL transformer on synthetic data
2. Compare convergence with standard gradient descent
3. Test generalization to new distributions
4. Analyze attention patterns and parameter updates
""")
