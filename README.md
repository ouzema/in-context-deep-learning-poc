# In-Context Deep Learning POC

A practical implementation of "In-Context Deep Learning via Transformer Models" for educational purposes.

## Project Overview

This project demonstrates how transformers can simulate gradient descent training of neural networks through In-Context Learning (ICL), based on the paper by Wu et al. (2024).

## Key Concepts

- **In-Context Learning (ICL)**: Learning during inference using task-specific examples
- **In-Context Gradient Descent (ICGD)**: Using transformers to simulate gradient descent without explicit parameter updates
- **Target**: Train a 2-3 layer neural network via ICL

## Real-World Application

This POC demonstrates:

1. How foundation models can train smaller models without retraining
2. Meta-learning capabilities of transformers
3. Efficient model adaptation through ICL

## Project Structure

```
├── src/
│   ├── models/
│   │   ├── target_network.py    # N-layer neural network to be trained
│   │   └── icl_transformer.py   # Transformer for ICL
│   ├── data/
│   │   └── dataset.py           # Synthetic data generation
│   ├── training/
│   │   └── trainer.py           # Training loops and utilities
│   └── utils/
│       └── visualization.py     # Plotting utilities
├── app.py                       # Streamlit application
├── experiments.py               # Comparison experiments
└── requirements.txt
```

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Features

### Interactive Streamlit Interface

1. **Configuration Panel**

   - Adjust target network architecture (layers, width)
   - Set training parameters (learning rate, epochs)
   - Choose data distribution

2. **Training Visualization**

   - Real-time loss curves (ICL vs Standard Training)
   - Weight evolution plots
   - Gradient approximation accuracy

3. **Comparison Mode**

   - Side-by-side ICL vs Traditional GD
   - Convergence speed analysis
   - Generalization tests

4. **Analysis Tools**
   - Attention weight visualization
   - Parameter trajectory plots
   - Error accumulation tracking

## Usage Example

```python
# Train transformer for ICL
python experiments.py --mode train --target_layers 3 --epochs 100

# Run Streamlit interface
streamlit run app.py
```

## Paper Reference

**In-Context Deep Learning via Transformer Models**

- Authors: Weimin Wu, Maojiang Su, Jerry Yao-Chieh Hu, Zhao Song, Han Liu
- arXiv: 2411.16549v2

## Educational Goals

This project helps understand:

- Transformer architecture and attention mechanisms
- Gradient descent and backpropagation
- Meta-learning and in-context learning
- Deep learning training dynamics
- Approximation theory in neural networks
