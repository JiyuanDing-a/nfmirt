"""Empirical study: ECPE (English Certificate of Proficiency Exam) data.

Real-data analysis with:
  - N = 2922 examinees
  - J = 28 items
  - K = 3 dimensions
  - 1 replication (no simulation randomness)

This study uses real ECPE data to evaluate model performance on an
empirical dataset with a known Q-matrix structure.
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
from nfmirt.data import transform
from config import EMPIRICAL_CONFIG

logging.basicConfig(level=logging.INFO)


def run_empirical(data_dir="data/ECPE_data", output_root="output/empirical"):
    """Run the ECPE empirical study.

    Parameters
    ----------
    data_dir : str
        Path to the directory containing train.csv and Q.csv.
    output_root : str
        Root directory for saving outputs.
    """
    N = EMPIRICAL_CONFIG['N']
    J = EMPIRICAL_CONFIG['J']
    K = EMPIRICAL_CONFIG['K']
    COR = EMPIRICAL_CONFIG['COR']
    TYPE = EMPIRICAL_CONFIG['TYPE']
    RANDOM = EMPIRICAL_CONFIG['RANDOM']
    SKEW = EMPIRICAL_CONFIG['SKEW']

    condition = f"ecpe_{N}_{K}"
    rep = 1

    print(f"\n=== Empirical Study | ECPE | N={N}, J={J}, K={K} ===\n")

    out_dir = os.path.join(output_root, condition, str(rep))
    os.makedirs(out_dir, exist_ok=True)

    train_data = pd.read_csv(os.path.join(data_dir, "train.csv"))
    df_item = pd.read_csv(os.path.join(data_dir, "Q.csv"))

    item2knowledge = {}
    knowledge_set = set()
    for _, row in df_item.iterrows():
        codes = list(eval(row['knowledge_code']))
        item2knowledge[row['item_id']] = codes
        knowledge_set.update(codes)

    knowledge_n = int(max(knowledge_set))

    train_loader = transform(
        train_data['user_id'].values,
        train_data['item_id'].values,
        item2knowledge,
        train_data['score'].values,
        batch_size=32,
        knowledge_n=knowledge_n,
    )
    val_loader = train_loader

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # --- NFMIRT (regularized) ---
    print("Training NFMIRT on ECPE data...")
    start = time.time()
    nfmirt = NFMIRT(knowledge_n, J, N)
    best_epoch = nfmirt.train(
        train_loader, val_loader,
        user_n=N, cor=COR, e=rep, k=K,
        type=TYPE, skew=SKEW,
        epoch=300, device=device,
        patience=10, lr=0.005,
    )
    nfmirt_time = time.time() - start
    print(f"NFMIRT training time: {nfmirt_time:.1f}s, best epoch: {best_epoch}")

    nfmirt.load(
        f"model/model{N}_{COR}_{K}{TYPE}{RANDOM}/{rep}/NIRTA/epoch{best_epoch}"
    )

    alpha = nfmirt.get_alpha(N)
    d_est = nfmirt.get_exer(J)

    pd.DataFrame(alpha).T.to_csv(os.path.join(out_dir, "theta_NFMIRT.csv"))
    pd.DataFrame(d_est).T.to_csv(os.path.join(out_dir, "d_NFMIRT.csv"))

    pd.DataFrame({'time_seconds': [nfmirt_time]}).to_csv(
        os.path.join(out_dir, "time_NFMIRT.csv"), index=False
    )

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

    print("Empirical study completed.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/ECPE_data', help='Path to ECPE data')
    parser.add_argument('--output', default='output/empirical', help='Output directory')
    args = parser.parse_args()
    run_empirical(data_dir=args.data_dir, output_root=args.output)
