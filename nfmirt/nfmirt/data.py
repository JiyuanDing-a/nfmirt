import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader


class QMatrixGenerator:
    """Generate Q-matrices for standard MIRT simulation designs.

    Supports independent (Ind), mixed (Mix), and between-item (Bet)
    designs for various dimension counts.

    Parameters
    ----------
    n_items : int
        Number of items (J).
    n_dims : int
        Number of knowledge dimensions (K).
    design : str, optional
        Design type: 'Ind', 'Mix', or 'Bet'. Default 'Mix'.
    """

    def __init__(self, n_items: int, n_dims: int, design: str = "Mix"):
        self.n_items = n_items
        self.n_dims = n_dims
        self.design = design

    def generate(self) -> np.ndarray:
        """Generate the Q-matrix.

        Returns
        -------
        np.ndarray
            Binary matrix of shape (n_items, n_dims).
        """
        j, k = self.n_items, self.n_dims
        Q = np.zeros((j, k), dtype=np.int32)
        dtype = self.design

        if k == 3 and dtype == "Ind":
            Q[0:10, 0] = 1
            Q[10:20, 1] = 1
            Q[20:30, 2] = 1
        elif k == 3 and dtype == "Mix":
            Q[[0, 1, 2, 3, 4, 15, 16, 17, 18, 23, 24, 25, 26, 27, 28, 29], 0] = 1
            Q[[5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29], 1] = 1
            Q[[10, 11, 12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29], 2] = 1
        elif k == 3 and dtype == "Bet":
            Q[list(range(0, 8)) + list(range(16, 30)), 0] = 1
            Q[list(range(0, 16)) + list(range(24, 30)), 1] = 1
            Q[list(range(8, 30)), 2] = 1
        elif k == 5 and dtype == "Ind":
            Q[0:10, 0] = 1
            Q[10:20, 1] = 1
            Q[20:30, 2] = 1
            Q[30:40, 3] = 1
            Q[40:50, 4] = 1
        elif k == 5 and dtype == "Mix":
            Q[[0, 1, 2, 3, 4, 25, 26, 27, 37, 38, 39, 40, 41, 46, 47, 48, 49], 0] = 1
            Q[[5, 6, 7, 8, 9, 25, 26, 27, 28, 29, 30, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49], 1] = 1
            Q[[10, 11, 12, 13, 14, 28, 29, 30, 31, 32, 33, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49], 2] = 1
            Q[[15, 16, 17, 18, 19, 31, 32, 33, 34, 35, 36, 42, 43, 44, 45, 46, 47, 48, 49], 3] = 1
            Q[[20, 21, 22, 23, 24, 34, 35, 36, 37, 38, 39, 44, 45, 48, 49], 4] = 1
        elif k == 5 and dtype == "Bet":
            Q[list(range(0, 4)) + list(range(16, 24)) + list(range(32, 42)) + list(range(44, 50)), 0] = 1
            Q[list(range(0, 8)) + list(range(20, 28)) + list(range(36, 44)) + list(range(46, 50)), 1] = 1
            Q[list(range(4, 12)) + list(range(20, 32)) + list(range(40, 46)) + [48, 49], 2] = 1
            Q[list(range(8, 16)) + list(range(24, 36)) + list(range(40, 48)), 3] = 1
            Q[list(range(12, 20)) + list(range(28, 40)) + list(range(42, 50)), 4] = 1
        elif k == 8 and dtype == "Ind":
            for d in range(8):
                Q[d * 10:(d + 1) * 10, d] = 1
        elif k == 10 and dtype == "Ind":
            for d in range(10):
                Q[d * 10:(d + 1) * 10, d] = 1
        elif k == 12 and dtype == "Ind":
            for d in range(12):
                Q[d * 10:(d + 1) * 10, d] = 1
        elif k == 15 and dtype == "Mix":
            Q[[0, 1, 2, 3, 4, 75, 76, 77, 87, 88, 89, 90, 91, 92, 135, 136, 137, 138, 139, 140, 141], 0] = 1
            Q[[5, 6, 7, 8, 9, 75, 76, 77, 78, 79, 80, 108, 109, 110, 111, 112, 113, 135, 136, 137, 138, 139, 140, 141], 1] = 1
            Q[[10, 11, 12, 13, 14, 78, 79, 80, 81, 82, 83, 108, 109, 110, 111, 112, 113, 114, 115, 116, 135, 136, 137, 138, 139, 140, 141], 2] = 1
            Q[[15, 16, 17, 18, 19, 81, 82, 83, 84, 85, 86, 111, 112, 113, 114, 115, 116, 117, 118, 119, 139, 140, 141, 142, 143, 144], 3] = 1
            Q[[20, 21, 22, 23, 24, 84, 85, 86, 87, 88, 89, 114, 115, 116, 117, 118, 119, 120, 121, 122, 139, 140, 141, 142, 143, 144], 4] = 1
            Q[[25, 26, 27, 28, 29, 90, 91, 92, 93, 94, 95, 114, 115, 116, 117, 118, 119, 120, 121, 122, 142, 143, 144, 145, 146, 147, 148, 149], 5] = 1
            Q[[30, 31, 32, 33, 34, 90, 91, 92, 93, 94, 95, 117, 118, 119, 120, 121, 122, 142, 143, 144, 145, 146, 147, 148, 149], 6] = 1
            Q[[35, 36, 37, 38, 39, 93, 94, 95, 96, 97, 98, 120, 121, 122, 123, 124, 125, 142, 143, 144, 145, 146, 147, 148, 149], 7] = 1
            Q[[40, 41, 42, 43, 44, 96, 97, 98, 99, 100, 101, 123, 124, 125, 126, 127, 128, 145, 146, 147, 148, 149], 8] = 1
            Q[[45, 46, 47, 48, 49, 96, 97, 98, 99, 100, 101, 123, 124, 125, 126, 127, 128, 145, 146, 147, 148, 149], 9] = 1
            Q[[50, 51, 52, 53, 54, 99, 105, 123, 131], 10] = 1
            Q[[55, 56, 57, 58, 59, 102, 103, 104, 105, 106, 107, 129, 130, 131, 132, 133, 134], 11] = 1
            Q[[60, 61, 62, 63, 64, 102, 103, 104, 105, 106, 107, 129, 130, 131, 132, 133, 134], 12] = 1
            Q[[65, 66, 67, 68, 69, 105, 106, 107, 108, 109, 110, 129, 130, 131, 132, 133, 134, 135, 136, 137], 13] = 1
            Q[[70, 71, 72, 73, 74, 108, 109, 110, 111, 112, 113, 132, 133, 134, 135, 136, 137], 14] = 1
        else:
            for d in range(k):
                Q[d * 10:(d + 1) * 10, d] = 1

        return Q

    def to_dataframe(self) -> pd.DataFrame:
        """Convert Q-matrix to a DataFrame with knowledge_code column.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns 'item_id' and 'knowledge_code'.
        """
        Q = self.generate()
        rows = []
        for i in range(self.n_items):
            codes = [d + 1 for d in range(self.n_dims) if Q[i, d] == 1]
            rows.append({
                'item_id': i + 1,
                'knowledge_code': str(codes)
            })
        return pd.DataFrame(rows)


def simulate_data(
    n_students: int,
    n_items: int,
    n_dims: int,
    design: str = "Mix",
    cor: float = 0.0,
    skew: float = 0.0,
    random_type: str = "non",
    seed: int = None,
) -> dict:
    """Simulate MIRT response data with a three-layer neural network.

    Generates student ability vectors (theta), item difficulty parameters (d),
    and binary response data according to a G-DINA style forward pass through
    a PosLinear-constrained neural network.

    Parameters
    ----------
    n_students : int
        Number of students (N).
    n_items : int
        Number of items (J).
    n_dims : int
        Number of knowledge dimensions (K).
    design : str, optional
        Q-matrix design: 'Ind', 'Mix', or 'Bet'.
    cor : float, optional
        Correlation among latent dimensions (0 to 1).
    skew : float, optional
        Skewness parameter for ability distribution.
    random_type : str, optional
        Randomization condition for true NN weights:
        - 'non': All weights = 1, biases = 0 (no randomness)
        - 'r_theta': Random W_theta and b_theta
        - 'r_P': Random W_logit and b_logit
        - 'r_all': Random W_theta, b_theta, W_logit, b_logit
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary containing:
        - 'y': np.ndarray (N, J) binary response matrix
        - 'theta': np.ndarray (N, K) true ability parameters
        - 'diff': np.ndarray (J,) true difficulty parameters
        - 'Qmatrix': np.ndarray (J, K) Q-matrix
        - 'train': pd.DataFrame training format (user_id, item_id, score)
        - 'Q': pd.DataFrame item-to-knowledge mapping
        - 'params': dict true NN weight/bias parameters
    """
    if seed is not None:
        np.random.seed(seed)

    Q = QMatrixGenerator(n_items, n_dims, design).generate()

    sigma = np.eye(n_dims)
    if n_dims > 1:
        for i in range(n_dims):
            for j in range(n_dims):
                if i != j:
                    sigma[i, j] = cor

    theta_true = np.random.multivariate_normal(
        mean=np.zeros(n_dims), cov=sigma, size=n_students
    )

    b_true = np.random.randn(n_items)

    if random_type == "non":
        W_theta = np.ones((n_dims, 1))
        b_theta = np.array([0.0])
        W_logit = np.array([1.0])
        b_logit = np.array([0.0])
    elif random_type == "r_theta":
        W_theta = np.random.uniform(0, 5, (n_dims, 1))
        b_theta = np.random.uniform(-1, 1, 1)
        W_logit = np.array([1.0])
        b_logit = np.array([0.0])
    elif random_type == "r_P":
        W_theta = np.ones((n_dims, 1))
        b_theta = np.array([0.0])
        W_logit = np.random.uniform(0, 5, 1)
        b_logit = np.random.uniform(-1, 1, 1)
    elif random_type == "r_all":
        W_theta = np.random.uniform(0, 5, (n_dims, 1))
        b_theta = np.random.uniform(-1, 1, 1)
        W_logit = np.random.uniform(0, 5, 1)
        b_logit = np.random.uniform(-1, 1, 1)
    else:
        W_theta = np.ones((n_dims, 1))
        b_theta = np.array([0.0])
        W_logit = np.array([1.0])
        b_logit = np.array([0.0])

    W_diff = np.array([1.0])
    b_diff = np.array([0.0])

    P_true = np.zeros((n_students, n_items))
    for i in range(n_items):
        q_vec = Q[i, :].reshape(1, -1)
        theta_q = theta_true * q_vec
        theta_scalar = theta_q @ W_theta + b_theta
        diff_scaled = b_true[i] * W_diff + b_diff
        logit = (theta_scalar - diff_scaled) * W_logit + b_logit
        P_true[:, i] = 1.0 / (1.0 + np.exp(-logit.flatten()))

    y = np.random.binomial(1, P_true)

    for _ in range(100):
        item_vars = y.var(axis=0)
        zero_var = np.where(item_vars == 0)[0]
        if len(zero_var) == 0:
            break
        for idx in zero_var:
            b_true[idx] = np.random.randn()
            q_vec = Q[idx, :].reshape(1, -1)
            theta_q = theta_true * q_vec
            theta_scalar = theta_q @ W_theta + b_theta
            diff_scaled = b_true[idx] * W_diff + b_diff
            logit = (theta_scalar - diff_scaled) * W_logit + b_logit
            P_true[:, idx] = 1.0 / (1.0 + np.exp(-logit.flatten()))
            y[:, idx] = np.random.binomial(1, P_true[:, idx])

    Q_df = QMatrixGenerator(n_items, n_dims, design).to_dataframe()
    train_rows = []
    for user in range(n_students):
        for item in range(n_items):
            train_rows.append({
                'user_id': user + 1,
                'item_id': item + 1,
                'score': int(y[user, item])
            })
    train_df = pd.DataFrame(train_rows)
    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    all_params = {
        'W_theta': W_theta,
        'b_theta': b_theta,
        'W_diff': W_diff,
        'b_diff': b_diff,
        'W_logit': W_logit,
        'b_logit': b_logit,
    }

    return {
        'y': y,
        'theta': theta_true,
        'diff': b_true,
        'Qmatrix': Q,
        'train': train_df,
        'Q': Q_df,
        'params': all_params,
    }


def transform(user, item, item2knowledge, score, batch_size, knowledge_n):
    """Build a DataLoader from user-item-score data.

    Parameters
    ----------
    user : array-like
        User IDs (1-indexed).
    item : array-like
        Item IDs (1-indexed).
    item2knowledge : dict
        Mapping from item ID (int) to list of knowledge codes.
    score : array-like
        Binary response scores.
    batch_size : int
        Batch size for the DataLoader.
    knowledge_n : int
        Total number of knowledge dimensions.

    Returns
    -------
    DataLoader
    """
    knowledge_emb = torch.zeros((len(item), knowledge_n))
    for idx in range(len(item)):
        knowledge_emb[idx][np.array(item2knowledge[item[idx]]) - 1] = 1.0

    data_set = TensorDataset(
        torch.tensor(user, dtype=torch.int64) - 1,
        torch.tensor(item, dtype=torch.int64) - 1,
        knowledge_emb,
        torch.tensor(score, dtype=torch.float32),
    )
    return DataLoader(data_set, batch_size=batch_size, shuffle=False)
