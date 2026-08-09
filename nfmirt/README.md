# NFMIRT: neural network-based flexible multidimensional item response theory

A Python package implementing the NFMIRT (neural network-based flexible multidimensional item response theory) model for cognitive diagnosis in educational and psychological measurement.

## Overview

NFMIRT uses a neural network with non-negative weight constraints to jointly estimate student latent ability parameters (theta) and item difficulty parameters (d) from binary response data. The model is designed for high-dimensional settings where traditional estimation methods (EM, QMCEM) become computationally intractable.

### Key Features

- **Two model variants**: `NIRT` (basic) and `NFMIRT` (regularized with AdamW, L2 embedding penalty, theta mean constraint, and adaptive learning rate)
- **PosLinear layers**: Linear layers with non-negative weight constraints for monotonic item characteristic curves
- **Q-matrix support**: Built-in generators for Ind, Mix, and Bet designs across dimension counts K = 3 to 15
- **Data simulation**: Reproduce all simulation studies from the paper
- **R interface**: Supplementary R wrapper via `reticulate`

## Installation

```bash
pip install git+https://github.com/anonymized/nfmirt.git
```

### Dependencies

- Python >= 3.8
- PyTorch >= 1.10
- NumPy, Pandas, scikit-learn, tqdm
- EduCDM (for base CDM class)

## Quick Start

```python
import torch
from nfmirt import NFMIRT
from nfmirt.data import simulate_data, transform

# Simulate data with 1000 students, 50 items, 5 dimensions
data = simulate_data(
    n_students=1000, n_items=50, n_dims=5,
    design="Mix", cor=0.0, random_type="non", seed=42,
)

# Build item-to-knowledge mapping
item2knowledge = {}
for _, row in data['Q'].iterrows():
    item2knowledge[row['item_id']] = list(eval(row['knowledge_code']))

# Create DataLoaders
train_loader = transform(
    data['train']['user_id'].values,
    data['train']['item_id'].values,
    item2knowledge,
    data['train']['score'].values,
    batch_size=32, knowledge_n=5,
)

# Train NFMIRT model
model = NFMIRT(knowledge_n=5, exer_n=50, student_n=1000)
best_epoch = model.train(
    train_loader, train_loader,
    user_n=1000, k=5, epoch=100, device="cpu", patience=5,
)

# Extract estimates
theta = model.get_alpha(1000)       # student abilities
difficulty = model.get_exer(50)     # item difficulties
layer_params = model.get_nn_layer_params()  # NN parameters
```

## Package Structure

```
nfmirt/
├── nfmirt/               # Core package
│   ├── __init__.py       # Exports: NIRT, NFMIRT, PosLinear, etc.
│   ├── layers.py         # PosLinear layer
│   ├── network.py        # Net (G-DINA network)
│   ├── nirt.py           # NIRT (basic model)
│   ├── nfmirt.py         # NFMIRT (regularized model)
│   ├── data.py           # Data loading, transform, simulation
│   └── utils.py          # Model save/load helpers
├── examples/             # Worked examples
│   ├── config.py         # Experiment parameter grids
│   ├── study1_low_dim.py
│   ├── study2_mid_dim.py
│   ├── study3_high_dim.py
│   └── study4_empirical.py
├── supplementary/
│   └── nfmirt.R          # R reticulate wrapper
├── tests/
│   └── test_nfmirt.py
├── pyproject.toml
└── README.md
```

## API Reference

### `NFMIRT(knowledge_n, exer_n, student_n)`

Regularized MIRT model with AdamW, L2 embedding penalty, theta mean constraint, and ReduceLROnPlateau scheduler.

| Method | Description |
|--------|-------------|
| `train(train_data, val_data, **kwargs)` | Train the model; returns best epoch number |
| `eval(test_data, **kwargs)` | Evaluate and save metrics (BIAS, MAE, RMSE, ACC, AUC) |
| `get_alpha(user_n)` | Get estimated student ability vectors |
| `get_exer(exer_n)` | Get estimated item difficulty parameters |
| `get_nn_layer_params()` | Extract trained PosLinear weights/biases |
| `load(filepath)` | Load saved model checkpoint |

### `NIRT(knowledge_n, exer_n, student_n)`

Basic MIRT model with plain Adam optimizer and no additional regularization. Same API as `NFMIRT`.

### `simulate_data(n_students, n_items, n_dims, design, cor, skew, random_type, seed)`

Generate simulated MIRT response data with ground-truth parameters.

### `transform(user, item, item2knowledge, score, batch_size, knowledge_n)`

Build a PyTorch DataLoader from tabular user-item-score data.

## Reproducing Simulation Studies

```bash
# Study 1: Low-dimensional (N=500/1000, K=3/5)
python examples/study1_low_dim.py

# Study 2: Compensatory/non-compensatory mixing
python examples/study2_mid_dim.py

# Study 3: High-dimensional (K=15)
python examples/study3_high_dim.py

# Empirical study (ECPE data)
python examples/study4_empirical.py --data_dir data/ECPE_data
```

## R Interface

```r
library(reticulate)
source("supplementary/nfmirt.R")

result <- nfmirt_train(train_df, Q_df, n_students=1000, n_items=50, n_dims=5)
theta  <- nfmirt_get_theta(result$model, n_students=1000)
d_est  <- nfmirt_get_difficulty(result$model, n_items=50)
```

## Citation

If you use this package in your research, please cite the corresponding paper.

## License

MIT
