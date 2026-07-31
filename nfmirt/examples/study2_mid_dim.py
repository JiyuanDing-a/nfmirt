"""Study 2: Mid-dimensional compensatory/non-compensatory mixing study.

Varying conditions:
  - N = 1000 students
  - J = 50 items
  - K = 5 dimensions
  - Mixed proportions of compensatory vs non-compensatory items: {0.3, 0.5, 0.7}
  - 30 replications per condition

This study investigates how the model performs when data generating
process contains a mix of compensatory (MIRT-style) and non-compensatory
(product-of-logistic) items.
"""

import logging
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nfmirt import NIRT, NFMIRT
from nfmirt.data import simulate_data, transform
from config import STUDY2_CONFIGS

logging.basicConfig(level=logging.INFO)


def generate_mixed_data(N, J, K, mix_ratio, design="Mix", seed=None):
    """Generate data with mixed compensatory and non-compensatory items.

    Parameters
    ----------
    N : int
        Number of students.
    J : int
        Number of items.
    K : int
        Number of dimensions.
    mix_ratio : float
        Proportion of non-compensatory items.
    design : str
        Q-matrix design.
    seed : int, optional
        Random seed.

    Returns
    -------
    dict
        Same structure as simulate_data().
    """
    if seed is not None:
        np.random.seed(seed)

    from nfmirt.data import QMatrixGenerator
    Q = QMatrixGenerator(J, K, design).generate()

    sigma = np.eye(K)
    theta_true = np.random.multivariate_normal(mean=np.zeros(K), cov=sigma, size=N)

    b_true = np.random.randn(J)

    n_non_comp = int(J * mix_ratio)
    item_types = np.array(['comp'] * J)
    non_comp_indices = np.random.choice(J, size=n_non_comp, replace=False)
    item_types[non_comp_indices] = 'non_comp'

    d_true = np.random.randn(J)

    P_true = np.zeros((N, J))
    for i in range(J):
        q_vec = Q[i, :]
        if item_types[i] == 'comp':
            theta_scalar = (theta_true * q_vec).sum(axis=1, keepdims=True)
            logit = theta_scalar - d_true[i]
        else:
            theta_q = theta_true * q_vec
            theta_q[theta_q == 0] = 1.0
            logit = np.prod(theta_q, axis=1, keepdims=True) - d_true[i]
        P_true[:, i] = 1.0 / (1.0 + np.exp(-logit.flatten()))

    y = np.random.binomial(1, P_true)

    for _ in range(100):
        item_vars = y.var(axis=0)
        zero_var = np.where(np.abs(item_vars) < 1e-8)[0]
        if len(zero_var) == 0:
            break
        for idx in zero_var:
            d_true[idx] = np.random.randn()
            q_vec = Q[idx, :]
            if item_types[idx] == 'comp':
                theta_scalar = (theta_true * q_vec).sum(axis=1, keepdims=True)
                logit = theta_scalar - d_true[idx]
            else:
                theta_q = theta_true * q_vec
                theta_q[theta_q == 0] = 1.0
                logit = np.prod(theta_q, axis=1, keepdims=True) - d_true[idx]
            P_true[:, idx] = 1.0 / (1.0 + np.exp(-logit.flatten()))
            y[:, idx] = np.random.binomial(1, P_true[:, idx])

    from nfmirt.data import QMatrixGenerator
    Q_df = QMatrixGenerator(J, K, design).to_dataframe()
    train_rows = []
    for user in range(N):
        for item in range(J):
            train_rows.append({
                'user_id': user + 1,
                'item_id': item + 1,
                'score': int(y[user, item])
            })
    train_df = pd.DataFrame(train_rows)
    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return {
        'y': y,
        'theta': theta_true,
        'diff': d_true,
        'Qmatrix': Q,
        'train': train_df,
        'Q': Q_df,
        'item_types': item_types,
    }


def run_study2(output_root="output/study2"):
    """Run all Study 2 configurations."""
    for N, J, K, COR, TYPE, MIX_RATIO, SKEW, E in STUDY2_CONFIGS:
        condition = f"{N}_{K}{TYPE}{MIX_RATIO}"

        for rep in range(1, E + 1):
            seed = rep
            print(f"\n=== Study 2 | {condition} | Rep {rep}/{E} ===\n")

            out_dir = os.path.join(output_root, condition, str(rep))
            os.makedirs(out_dir, exist_ok=True)

            data = generate_mixed_data(N, J, K, MIX_RATIO, design=TYPE, seed=seed)

            data['train'].to_csv(os.path.join(out_dir, "train.csv"), index=False)
            data['Q'].to_csv(os.path.join(out_dir, "Q.csv"), index=False)
            pd.DataFrame(data['y']).to_csv(os.path.join(out_dir, "y.csv"), index=False)
            pd.DataFrame(data['theta']).to_csv(os.path.join(out_dir, "theta.csv"), index=False)
            pd.DataFrame({'diff': data['diff']}).to_csv(os.path.join(out_dir, "diff.csv"), index=False)

            item2knowledge = {}
            for _, row in data['Q'].iterrows():
                item2knowledge[row['item_id']] = list(eval(row['knowledge_code']))

            train_loader = transform(
                data['train']['user_id'].values,
                data['train']['item_id'].values,
                item2knowledge,
                data['train']['score'].values,
                batch_size=32, knowledge_n=K,
            )
            val_loader = train_loader

            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

            nfmirt = NFMIRT(K, J, N)
            best_epoch = nfmirt.train(
                train_loader, val_loader, user_n=N, cor=0, e=rep, k=K,
                type=TYPE, skew=0, epoch=100, device=device, patience=5,
            )

            alpha = nfmirt.get_alpha(N)
            d_est = nfmirt.get_exer(J)
            pd.DataFrame(alpha).T.to_csv(os.path.join(out_dir, "theta_NFMIRT.csv"))
            pd.DataFrame(d_est).T.to_csv(os.path.join(out_dir, "d_NFMIRT.csv"))


if __name__ == "__main__":
    run_study2()
