# 🧠 Multilayer Perceptron

A **from-scratch** implementation of a Multilayer Perceptron (MLP) neural network using only NumPy, designed for binary classification of breast cancer diagnosis (Benign vs Malignant).

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Latest-orange.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Data Splitting](#data-splitting)
  - [Training](#training)
  - [Prediction](#prediction)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Configuration Options](#configuration-options)
- [Examples](#examples)
- [Technical Details](#technical-details)
- [Contributing](#contributing)

## 🎯 Overview

This project implements a **Multilayer Perceptron (MLP)** neural network entirely from scratch using NumPy. It's designed to classify breast cancer tumors as benign or malignant based on various tumor characteristics. The implementation includes:

- Custom forward and backward propagation
- Multiple activation functions (ReLU, Sigmoid, Softmax)
- Two loss functions (Binary and Categorical Cross-Entropy)
- Early stopping mechanism
- Learning curve visualization
- Model persistence (save/load)

## ✨ Features

- 🔢 **Pure NumPy Implementation** - No deep learning frameworks required
- 🎨 **Flexible Architecture** - Configurable number of layers and neurons
- 📊 **Multiple Loss Functions** - Binary and Categorical Cross-Entropy
- 🚀 **Activation Functions** - ReLU, Sigmoid, and Softmax
- 🎯 **Early Stopping** - Prevents overfitting with patience-based stopping
- 📈 **Visualization** - Training/validation loss and accuracy curves
- 💾 **Model Persistence** - Save and load trained models
- ⚙️ **Weight Initialization** - He Uniform and Random Normal
- 🔄 **Data Standardization** - Automatic feature scaling
- 📉 **Batch Training** - Configurable batch sizes for efficient training

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/Loethil/multilayer_perceptron.git
cd multilayer_perceptron
```
   
   > **Note**: Replace the URL with your own fork if you've forked this repository.

2. **Install dependencies**
```bash
pip install numpy pandas matplotlib
```

Alternatively, you can create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install numpy pandas matplotlib
```

## 🏃 Quick Start

```bash
# Navigate to src directory
cd src

# 1. Split your dataset (optional if you already have train/val splits)
python split_data.py --dataset ./data/data.csv --seed 42

# 2. Train the model
python train.py --epochs 150 --layer "24 24 24" --learning_rate 0.001

# 3. Make predictions
python predict.py --pred_dataset ./data/val.csv --saved_model ./saved_model/best_model.npz
```

## 📖 Usage

### Data Splitting

Split your dataset into training and validation sets:

```bash
cd src
python split_data.py --dataset ./data/data.csv --seed 42
```

> **Note**: All commands should be run from the `src/` directory.

**Parameters:**
- `--dataset`: Path to your dataset (default: `./data/data.csv`)
- `--seed`: Random seed for reproducibility (default: `1349` - arbitrary value used by the project)
- Train/validation split ratio is 80/20

**Expected CSV Format:**
```
id,diagnosis,radius_mean,texture_mean,perimeter_mean,...
842302,M,17.99,10.38,122.8,...
842517,M,20.57,17.77,132.9,...
```

### Training

Train a neural network on your dataset:

```bash
cd src
python train.py \
  --epochs 150 \
  --layer "24 24 24" \
  --loss binaryCrossEntropy \
  --batch_size 8 \
  --learning_rate 0.001 \
  --weights_init heUniform \
  --train_path ./data/train.csv \
  --val_path ./data/val.csv \
  --seed 42 \
  --show_graphs
```

**Key Parameters:**
- `--epochs`: Number of training epochs (default: `84` - project default)
- `--layer`: Hidden layer sizes as space-separated string (e.g., `"24 24 24"`)
- `--loss`: Loss function - `binaryCrossEntropy` or `categoricalCrossEntropy`
- `--batch_size`: Mini-batch size (default: `8`)
- `--learning_rate`: Learning rate (default: `0.001`)
- `--weights_init`: Weight initialization - `heUniform` or `randN`
- `--show_graphs`: Display training curves after training
- `--seed`: Random seed for reproducibility (optional, no default)

**Output:**
- Trained model saved to `./saved_model/best_model.npz`
- Training history saved to `./train_hist/last_train_hist.csv`
- Console output showing epoch-by-epoch metrics

### Prediction

Make predictions using a trained model:

```bash
cd src
python predict.py \
  --pred_dataset ./data/val.csv \
  --saved_model ./saved_model/best_model.npz
```

**Parameters:**
- `--pred_dataset`: Path to dataset for predictions (default: `./data/predict.csv`)
- `--saved_model`: Path to saved model file (default: `./saved_model/best_model.npz`)

**Output Format:**
```
Predictions:
  - Patient ID 842302: Malignant
  - Patient ID 842517: Malignant
  - Patient ID 84300903: Benign
  ...

Evaluation Metrics:  # (if diagnosis column is present)
  - Loss: 0.1234
  - Accuracy: 98.50%
```

## 📁 Project Structure

```
multilayer_perceptron/
├── README.md                       # This file
├── src/
│   ├── train.py                   # Training script
│   ├── predict.py                 # Prediction script
│   ├── split_data.py              # Data splitting utility
│   ├── mlp/                       # Core MLP implementation
│   │   ├── multilayerPerceptron.py  # Main MLP class
│   │   ├── activations.py         # Activation functions
│   │   ├── losses.py              # Loss functions
│   │   └── utils.py               # Utility functions
│   ├── data/                      # Dataset directory
│   │   ├── data.csv               # Full dataset
│   │   ├── train.csv              # Training set
│   │   └── val.csv                # Validation set
│   ├── saved_model/               # Saved model weights
│   │   └── best_model.npz
│   └── train_hist/                # Training history logs
│       └── last_train_hist.csv
└── .gitignore
```

## 🏗️ Model Architecture

### Network Structure

The MLP consists of:
- **Input Layer**: Automatically sized based on feature count (30 features for breast cancer dataset)
- **Hidden Layers**: Configurable number and size (e.g., `[24, 24, 24]`)
- **Output Layer**: 
  - 1 neuron with sigmoid for binary classification
  - 2 neurons with softmax for categorical classification

### Supported Configurations

#### Binary Cross-Entropy (Recommended)
- Hidden layers: ReLU activation
- Output layer: Sigmoid activation
- Output: Single probability value [0, 1]

#### Categorical Cross-Entropy
- Hidden layers: Sigmoid activation
- Output layer: Softmax activation
- Output: Probability distribution [p_benign, p_malignant]

### Training Process

1. **Forward Propagation**: Compute activations layer by layer
2. **Loss Calculation**: Binary or Categorical Cross-Entropy
3. **Backward Propagation**: Compute gradients using chain rule
4. **Weight Update**: Apply gradient descent with learning rate
5. **Early Stopping**: Monitor validation loss with patience=10

## ⚙️ Configuration Options

### Loss Functions

| Loss Function | Use Case | Output Activation |
|--------------|----------|-------------------|
| `binaryCrossEntropy` | Binary classification (Benign/Malignant) | Sigmoid |
| `categoricalCrossEntropy` | Multi-class classification | Softmax |

### Activation Functions

| Activation | Formula | Use Case |
|-----------|---------|----------|
| **ReLU** | `max(0, x)` | Hidden layers (prevents vanishing gradients) |
| **Sigmoid** | `1 / (1 + e^(-x))` | Binary output layer |
| **Softmax** | `e^x / Σe^x` | Multi-class output layer |

### Weight Initialization

| Method | Description | Best For |
|--------|-------------|----------|
| `heUniform` | He initialization with uniform distribution | ReLU activation |
| `randN` | Random normal distribution | Sigmoid activation |

## 💡 Examples

### Example 1: Basic Training

```bash
cd src
python train.py --epochs 100 --layer "24 24" --learning_rate 0.01
```

### Example 2: Complex Architecture

```bash
cd src
python train.py \
  --epochs 200 \
  --layer "64 32 16" \
  --batch_size 16 \
  --learning_rate 0.001 \
  --weights_init heUniform \
  --show_graphs
```

### Example 3: Reproducible Training

```bash
cd src
python train.py \
  --seed 42 \
  --epochs 150 \
  --layer "24 24 24" \
  --loss binaryCrossEntropy \
  --batch_size 8 \
  --learning_rate 0.001
```

### Example 4: Categorical Cross-Entropy

```bash
cd src
python train.py \
  --epochs 150 \
  --layer "24 24 24" \
  --loss categoricalCrossEntropy \
  --learning_rate 0.01
```

## 🔬 Technical Details

### Features Used

The breast cancer dataset includes 30 features computed from tumor images:

- **Mean values**: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
- **Standard error**: Same 10 measurements
- **Worst values**: Same 10 measurements (largest/worst values)

### Data Preprocessing

1. **Standardization**: Features are standardized using z-score normalization
   ```
   X_standardized = (X - mean) / std
   ```

2. **Label Encoding**:
   - Benign (B) → 0
   - Malignant (M) → 1

### Early Stopping

The model implements early stopping to prevent overfitting:
- Monitors validation loss
- Patience: 10 epochs (hardcoded in `multilayerPerceptron.py`, not exposed as CLI parameter)
- Min delta: 1e-4
- Restores best weights when stopped
- Automatically saves the best model during training

### Performance Metrics

During training, the model tracks:
- **Training Loss**: Loss on training set
- **Validation Loss**: Loss on validation set
- **Training Accuracy**: Classification accuracy on training set
- **Validation Accuracy**: Classification accuracy on validation set

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- Breast Cancer Wisconsin (Diagnostic) Dataset
- Inspired by classic neural network implementations
- Built as a learning project to understand deep learning fundamentals

---

**Note**: This is an educational implementation. For production use cases, consider using established frameworks like TensorFlow, PyTorch, or scikit-learn.

