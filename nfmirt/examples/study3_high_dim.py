"""Study 3: High-dimensional simulation study.

Varying conditions:
  - N = 1000 students
  - J = 150 items
  - K = 15 dimensions
  - COR = 0.0
  - TYPE = "Mix"
  - 10 replications

This study evaluates performance in high-dimensional settings (K=15).
Only JML, VAE, and NFMIRT are compared (EM and QMCEM are intractable).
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
from config import STUDY3_CONFIGS

logging.basicConfig(level=logging.INFO)


def run_study3(output_root="output/study3"):
    """Run all Study 3 configurations."""
    for N, J, K, COR, TYPE, RANDOM, SKEW, E in STUDY3_CONFIGS:
        condition = f"{N}_{COR}_{K}{TYPE}_{RANDOM}"

        for rep in range(1, E + 1):
            seed = rep
            print(f"\n=== Study 3 (High-Dim) | {condition} | Rep {rep}/{E} ===\n")

            out_dir = os.path.join(output_root, condition, str(rep))
            os.makedirs(out_dir, exist_ok=True)

            data = simulate_data(
                n_students=N, n_items=J, n_dims=K,
                design=TYPE, cor=COR, skew=SKEW,
                random_type=RANDOM, seed=seed,
            )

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
                train_loader, val_loader, user_n=N, cor=COR, e=rep, k=K,
                type=TYPE, skew=SKEW, epoch=100, device=device, patience=10,
            )

            alpha = nfmirt.get_alpha(N)
            d_est = nfmirt.get_exer(J)
            pd.DataFrame(alpha).T.to_csv(os.path.join(out_dir, "theta_NFMIRT.csv"))
            pd.DataFrame(d_est).T.to_csv(os.path.join(out_dir, "d_NFMIRT.csv"))

            layer_params = nfmirt.get_nn_layer_params(device=device)
            rows = []
            for name, param in layer_params.items():
                flat_values = param.flatten()
                p25, p50, p75 = np.percentile(flat_values, [25, 50, 75])
                stats = {
                    'min': flat_values.min(), 'max': flat_values.max(),
                    'mean': flat_values.mean(), 'std': flat_values.std(),
                    'p25': p25, 'p50': p50, 'p75': p75, 'shape': str(param.shape),
                }
                for idx, val in enumerate(flat_values):
                    rows.append({
                        'layer': name, 'element_index': idx, 'value': val, **stats
                    })
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "layer_params.csv"), index=False)


if __name__ == "__main__":
    run_study3()
