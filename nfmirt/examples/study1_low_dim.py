"""Study 1: Low-dimensional simulation study.

Varying conditions:
  - N = {500, 1000} students
  - J = {30, 50} items
  - K = {3, 5} dimensions
  - COR = {0.0, 0.5} dimension correlations
  - TYPE = "Mix"
  - RANDOM = "r_all" (all NN weights randomized)
  - 30 replications per condition

Compares NIRT and NFMIRT against baseline methods (EM, QMCEM, JML, VAE).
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
from config import STUDY1_CONFIGS

logging.basicConfig(level=logging.INFO)


def run_study1(output_root="output/study1"):
    """Run all Study 1 configurations.

    For each condition, simulated data is generated, and both NIRT and
    NFMIRT models are trained. Estimated theta and difficulty parameters
    are saved alongside timing information.
    """
    for N, J, K, COR, TYPE, RANDOM, SKEW, E in STUDY1_CONFIGS:
        condition = f"{N}_{COR}_{K}{TYPE}_{RANDOM}"

        for rep in range(1, E + 1):
            seed = rep
            print(f"\n=== Study 1 | {condition} | Rep {rep}/{E} ===\n")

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
            pd.DataFrame(data['Qmatrix']).to_csv(os.path.join(out_dir, "Qmatrix.csv"), index=False)

            item2knowledge = {}
            for _, row in data['Q'].iterrows():
                item2knowledge[row['item_id']] = list(eval(row['knowledge_code']))

            knowledge_n = K

            train_loader = transform(
                data['train']['user_id'].values,
                data['train']['item_id'].values,
                item2knowledge,
                data['train']['score'].values,
                batch_size=32,
                knowledge_n=knowledge_n,
            )
            val_loader = transform(
                data['train']['user_id'].values,
                data['train']['item_id'].values,
                item2knowledge,
                data['train']['score'].values,
                batch_size=32,
                knowledge_n=knowledge_n,
            )

            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

            # --- NIRT (basic) ---
            print("Training NIRT (basic)...")
            start = time.time()
            nirt = NIRT(knowledge_n, J, N)
            best_epoch = nirt.train(
                train_loader, val_loader, user_n=N, cor=COR, e=rep, k=K,
                type=TYPE, skew=SKEW, epoch=100, device=device,
                patience=5,
            )
            nirt_time = time.time() - start
            print(f"NIRT training time: {nirt_time:.1f}s, best epoch: {best_epoch}")

            alpha_nirt = nirt.get_alpha(N)
            d_nirt = nirt.get_exer(J)
            pd.DataFrame(alpha_nirt).T.to_csv(os.path.join(out_dir, "theta_NIRT.csv"))
            pd.DataFrame(d_nirt).T.to_csv(os.path.join(out_dir, "d_NIRT.csv"))

            # --- NFMIRT (regularized) ---
            print("Training NFMIRT (regularized)...")
            start = time.time()
            nfmirt = NFMIRT(knowledge_n, J, N)
            best_epoch = nfmirt.train(
                train_loader, val_loader, user_n=N, cor=COR, e=rep, k=K,
                type=TYPE, skew=SKEW, epoch=100, device=device,
                patience=5,
            )
            nfmirt_time = time.time() - start
            print(f"NFMIRT training time: {nfmirt_time:.1f}s, best epoch: {best_epoch}")

            alpha_nfmirt = nfmirt.get_alpha(N)
            d_nfmirt = nfmirt.get_exer(J)
            pd.DataFrame(alpha_nfmirt).T.to_csv(os.path.join(out_dir, "theta_NFMIRT.csv"))
            pd.DataFrame(d_nfmirt).T.to_csv(os.path.join(out_dir, "d_NFMIRT.csv"))


if __name__ == "__main__":
    run_study1()
