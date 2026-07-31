import logging
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score
import pandas as pd

from .network import Net
from .utils import save_model

logger = logging.getLogger(__name__)

# --- Regularization hyperparameters ---
WEIGHT_DECAY = 1e-3
L2_EMBED_COEF = 5e-4
THETA_MEAN_PENALTY = 0.005
LR_FACTOR = 0.5
LR_PATIENCE = 10
LR_MIN = 1e-7


class NFMIRT:
    """Regularized Neural Network-based MIRT model (NFMIRT).

    Extends the NIRT architecture with three additional regularization
    strategies and adaptive learning rate scheduling:

    1. AdamW optimizer with weight decay (``weight_decay``).
    2. Explicit L2 penalty on embedding weights (theta and difficulty).
    3. Theta mean penalty to anchor the latent scale origin.
    4. ReduceLROnPlateau scheduler for adaptive learning rate.

    Parameters
    ----------
    knowledge_n : int
        Number of latent knowledge dimensions (K).
    exer_n : int
        Number of items (J).
    student_n : int
        Number of students (N).
    """

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int):
        self.nirt_net = Net(knowledge_n, exer_n, student_n)

    def train(
        self,
        train_data,
        val_data,
        epoch: int = 100,
        device: str = "cpu",
        lr: float = 0.005,
        patience: int = 5,
        epsilon: float = 0.001,
        weight_decay: float = WEIGHT_DECAY,
        l2_embed_coef: float = L2_EMBED_COEF,
        theta_mean_penalty: float = THETA_MEAN_PENALTY,
        lr_factor: float = LR_FACTOR,
        lr_patience: int = LR_PATIENCE,
        lr_min: float = LR_MIN,
        model_dir: str = "model",
        result_dir: str = "result",
        user_n: int = None,
        cor: float = 0,
        e: int = 1,
        k: int = None,
        type: str = "Mix",
        skew: float = 0,
        verbose: bool = True,
    ):
        """Train the NFMIRT model with regularization.

        Parameters
        ----------
        train_data : DataLoader
            Training data batches.
        val_data : DataLoader
            Validation data batches.
        epoch : int, optional
            Maximum number of training epochs.
        device : str, optional
            Device to use ('cpu' or 'cuda:0').
        lr : float, optional
            Initial learning rate.
        patience : int, optional
            Early stopping patience.
        epsilon : float, optional
            Early stopping improvement threshold.
        weight_decay : float, optional
            AdamW weight decay coefficient.
        l2_embed_coef : float, optional
            Coefficient for explicit L2 penalty on embedding weights.
        theta_mean_penalty : float, optional
            Coefficient for theta mean regularization.
        lr_factor : float, optional
            Factor to reduce learning rate when triggered.
        lr_patience : int, optional
            Epochs without val_loss improvement before LR reduction.
        lr_min : float, optional
            Minimum learning rate floor.
        model_dir : str, optional
            Directory for saving model checkpoints.
        result_dir : str, optional
            Directory for saving training logs.
        user_n, cor, e, k, type, skew : optional
            Parameters used for output path naming.
        verbose : bool, optional
            Whether to print progress.

        Returns
        -------
        int
            The epoch number with the best validation loss.
        """
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.train()
        loss_function = nn.BCELoss()

        optimizer = optim.AdamW(
            self.nirt_net.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=lr_factor,
            patience=lr_patience,
            min_lr=lr_min,
        )

        best_epoch = 1
        best_loss = np.inf
        epochs_without_improvement = 0

        for epoch_i in range(epoch):
            batch_count = 0
            train_loss = []
            train_y_true, train_y_pred = [], []

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=not verbose):
                batch_count += 1
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = y.to(device)

                pred = self.nirt_net.forward(user_id, item_id, knowledge_emb)
                train_y_pred.extend(pred.detach().cpu().tolist())
                train_y_true.extend(y.tolist())

                bce_loss = loss_function(pred, y)

                l2_embed = l2_embed_coef * (
                    self.nirt_net.a.weight.pow(2).mean() +
                    self.nirt_net.b.weight.pow(2).mean()
                )

                theta_mean = self.nirt_net.get_theta_mean(user_id, knowledge_emb)
                mean_penalty = theta_mean_penalty * theta_mean.pow(2)

                total_loss = bce_loss + l2_embed + mean_penalty

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                train_loss.append(total_loss.mean().item())

            train_loss = np.mean(train_loss)
            train_acc = accuracy_score(train_y_true, np.array(train_y_pred) >= 0.5)

            import os
            save_path = f"{model_dir}/model{user_n}_{cor}_{k}{type}{skew}/{e}/NIRTA/epoch{epoch_i + 1}"
            save_model(self.nirt_net, save_path)

            val_loss_list = []
            val_y_true, val_y_pred = [], []
            with torch.no_grad():
                for batch_data in tqdm(val_data, "Evaluating", disable=not verbose):
                    user_id, item_id, knowledge_emb, y = batch_data
                    user_id = user_id.to(device)
                    item_id = item_id.to(device)
                    knowledge_emb = knowledge_emb.to(device)
                    y = y.to(device)
                    pred = self.nirt_net.forward(user_id, item_id, knowledge_emb)
                    val_y_pred.extend(pred.detach().cpu().tolist())
                    val_y_true.extend(y.tolist())
                    loss = loss_function(pred, y)
                    val_loss_list.append(loss.mean().item())

            val_loss = np.mean(val_loss_list)
            val_acc = accuracy_score(val_y_true, np.array(val_y_pred) >= 0.5)

            prev_lr = optimizer.param_groups[0]['lr']
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']
            if current_lr < prev_lr and verbose:
                print(f'[LR Scheduler] Epoch {epoch_i + 1}: lr reduced {prev_lr:.2e} -> {current_lr:.2e}')

            val_log_path = f"{result_dir}/result{user_n}_{cor}_{k}{type}{skew}/{e}/NIRTA_val.txt"
            os.makedirs(os.path.dirname(val_log_path), exist_ok=True)
            with open(val_log_path, 'a', encoding='utf8') as f:
                f.write(
                    '[Epoch %d] Train ACC/loss: %.3f, %.3f  Val ACC/loss: %.3f, %.3f  LR: %.2e\n' % (
                        epoch_i + 1, train_acc, train_loss, val_acc, val_loss, current_lr
                    )
                )

            if best_loss - val_loss >= epsilon:
                best_loss = val_loss
                best_epoch = epoch_i + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement == patience:
                if verbose:
                    print('Early stopping at epoch {}...'.format(epoch_i + 1))
                break

        os.makedirs(os.path.dirname(val_log_path), exist_ok=True)
        with open(val_log_path, 'a', encoding='utf8') as f:
            f.write('best_epoch: %d\n' % best_epoch)

        return best_epoch

    def eval(
        self,
        test_data,
        device: str = "cpu",
        result_dir: str = "result",
        e: int = 1,
        k: int = None,
        type: str = "Mix",
        skew: float = 0,
        user_n: int = None,
        cor: float = 0,
    ):
        """Evaluate the NFMIRT model on test data.

        Parameters
        ----------
        test_data : DataLoader
            Test data batches.
        device : str, optional
            Device to use.
        result_dir : str, optional
            Directory for saving evaluation results.
        e, k, type, skew, user_n, cor : optional
            Parameters used for output path naming.
        """
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.eval()
        with torch.no_grad():
            y_true, y_pred = [], []
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                pred = self.nirt_net(user_id, item_id, knowledge_emb)
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

            bias = np.average(np.array(y_true) - np.array(y_pred))
            mae = np.average(abs(np.array(y_true) - np.array(y_pred)))
            rmse = np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))
            acc = accuracy_score(y_true, np.array(y_pred) >= 0.5)
            auc = roc_auc_score(y_true, y_pred)

            import os
            pred_save_path = f"{result_dir}{user_n}_{cor}/{e}/NIRTA_pred.csv"
            os.makedirs(os.path.dirname(pred_save_path), exist_ok=True)
            pd.DataFrame(y_pred).to_csv(pred_save_path)
            test = pd.DataFrame(data=[bias, mae, rmse, acc, auc]).T
            test.columns = ['BIAS', 'MAE', 'RMSE', 'ACC', 'AUC']
            test_path = f"{result_dir}/result{user_n}_{cor}_{k}{type}{skew}/{e}/NIRTA_test.csv"
            os.makedirs(os.path.dirname(test_path), exist_ok=True)
            test.to_csv(test_path)

    def get_alpha(self, user_n: int, device: str = "cpu") -> dict:
        """Get estimated student ability parameters (theta)."""
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.eval()
        stu_params_dict = {}
        for user_id in range(user_n):
            status = self.nirt_net.get_alpha_status(torch.LongTensor([user_id]))
            stu_params_dict[user_id + 1] = status.tolist()[0]
        return stu_params_dict

    def get_exer(self, exer_n: int, device: str = "cpu") -> dict:
        """Get estimated item difficulty parameters (d)."""
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.eval()
        exer_params_dict = {}
        for exer_id in range(exer_n):
            b = self.nirt_net.get_exer_status(torch.LongTensor([exer_id]))
            exer_params_dict[exer_id + 1] = b.tolist()[0]
        return exer_params_dict

    def get_nn_layer_params(self, device: str = "cpu") -> dict:
        """Extract trained neural network layer parameters."""
        import torch.nn.functional as F
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.eval()

        def transform_to_positive(weight_tensor):
            return 2 * F.relu(1 * torch.neg(weight_tensor)) + weight_tensor

        params = {}
        w3 = transform_to_positive(self.nirt_net.prednet_full3.weight).detach().cpu().numpy()
        b3 = self.nirt_net.prednet_full3.bias.detach().cpu().numpy()
        params['prednet_full3_weight'] = w3
        params['prednet_full3_bias'] = b3

        w33 = transform_to_positive(self.nirt_net.prednet_full33.weight).detach().cpu().numpy()
        b33 = self.nirt_net.prednet_full33.bias.detach().cpu().numpy()
        params['prednet_full33_weight'] = w33
        params['prednet_full33_bias'] = b33

        w333 = transform_to_positive(self.nirt_net.prednet_full333.weight).detach().cpu().numpy()
        b333 = self.nirt_net.prednet_full333.bias.detach().cpu().numpy()
        params['prednet_full333_weight'] = w333
        params['prednet_full333_bias'] = b333

        return params

    def load(self, filepath: str):
        """Load model parameters from a saved checkpoint."""
        self.nirt_net.load_state_dict(torch.load(filepath))
        logger.info("load parameters from %s" % filepath)
