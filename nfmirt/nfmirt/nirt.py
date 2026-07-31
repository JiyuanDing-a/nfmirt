import logging
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score
from EduCDM import CDM
import pandas as pd

from .network import Net
from .utils import save_model

logger = logging.getLogger(__name__)


class NIRT(CDM):
    """Neural network-based Item Response Theory model (NIRT).

    A G-DINA style model that jointly estimates student latent ability
    parameters (theta) and item difficulty parameters (d) using a
    non-negative weight-constrained neural network.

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
        super(NIRT, self).__init__()
        self.nirt_net = Net(knowledge_n, exer_n, student_n)

    def train(
        self,
        train_data,
        val_data,
        user_n: int = None,
        cor: float = 0,
        e: int = 1,
        k: int = None,
        type: str = "Mix",
        skew: float = 0,
        epoch: int = 100,
        device: str = "cpu",
        lr: float = 0.0005,
        patience: int = 5,
        epsilon: float = 0.001,
        model_dir: str = "model",
        result_dir: str = "result",
        verbose: bool = True,
    ):
        """Train the NIRT model.

        Parameters
        ----------
        train_data : DataLoader
            Training data batches of (user_id, item_id, knowledge_emb, y).
        val_data : DataLoader
            Validation data in the same format.
        user_n : int, optional
            Number of students (for output path naming).
        cor : float, optional
            Dimension correlation parameter (for output path naming).
        e : int, optional
            Experiment replication index.
        k : int, optional
            Number of knowledge dimensions (for output path naming).
        type : str, optional
            Design type (for output path naming).
        skew : float, optional
            Skew parameter (for output path naming).
        epoch : int, optional
            Maximum number of training epochs.
        device : str, optional
            Device to use ('cpu' or 'cuda:0').
        lr : float, optional
            Learning rate for the Adam optimizer.
        patience : int, optional
            Number of epochs without improvement before early stopping.
        epsilon : float, optional
            Minimum improvement threshold for early stopping.
        model_dir : str, optional
            Directory for saving model checkpoints.
        result_dir : str, optional
            Directory for saving training logs.
        verbose : bool, optional
            Whether to print progress information.

        Returns
        -------
        int
            The epoch number with the best validation loss.
        """
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.train()
        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.nirt_net.parameters(), lr=lr)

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

                loss = loss_function(pred, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss.append(loss.mean().item())

            train_loss = np.mean(train_loss)
            train_acc = accuracy_score(train_y_true, np.array(train_y_pred) >= 0.5)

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

            val_log_path = f"{result_dir}/result{user_n}_{cor}_{k}{type}{skew}/{e}/NIRTA_val.txt"
            import os
            os.makedirs(os.path.dirname(val_log_path), exist_ok=True)
            with open(val_log_path, 'a', encoding='utf8') as f:
                f.write(
                    '[Epoch %d] Train ACC/loss: %.3f, %.3f  Val ACC/loss: %.3f, %.3f\n' % (
                        epoch_i + 1, train_acc, train_loss, val_acc, val_loss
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
        e: int = 1,
        k: int = None,
        type: str = "Mix",
        skew: float = 0,
        user_n: int = None,
        cor: float = 0,
        device: str = "cpu",
        result_dir: str = "result",
    ):
        """Evaluate the NIRT model on test data.

        Computes BIAS, MAE, RMSE, ACC, and AUC metrics.

        Parameters
        ----------
        test_data : DataLoader
            Test data batches.
        e : int, optional
            Experiment replication index.
        k : int, optional
            Number of knowledge dimensions.
        type : str, optional
            Design type.
        skew : float, optional
            Skew parameter.
        user_n : int, optional
            Number of students.
        cor : float, optional
            Dimension correlation.
        device : str, optional
            Device to use.
        result_dir : str, optional
            Directory for saving evaluation results.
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
        """Get estimated student ability parameters (theta).

        Returns
        -------
        dict
            Mapping from student ID (1-indexed) to ability vector.
        """
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.eval()
        stu_params_dict = {}
        for user_id in range(user_n):
            status = self.nirt_net.get_alpha_status(torch.LongTensor([user_id]))
            stu_params_dict[user_id + 1] = status.tolist()[0]
        return stu_params_dict

    def get_exer(self, exer_n: int, device: str = "cpu") -> dict:
        """Get estimated item difficulty parameters (d).

        Returns
        -------
        dict
            Mapping from item ID (1-indexed) to difficulty scalar.
        """
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.eval()
        exer_params_dict = {}
        for exer_id in range(exer_n):
            b = self.nirt_net.get_exer_status(torch.LongTensor([exer_id]))
            exer_params_dict[exer_id + 1] = b.tolist()[0]
        return exer_params_dict

    def get_possible(self, exer_n: int, user_n: int, knowledge_emb, device: str = "cpu") -> dict:
        """Compute predicted probability for all student-item pairs.

        Returns
        -------
        dict
            Mapping from (student_id, item_id) to predicted probability.
        """
        self.nirt_net = self.nirt_net.to(device)
        self.nirt_net.eval()
        possible_dict = {}
        for user_id in range(user_n):
            for exer_id in range(exer_n):
                status = self.nirt_net.get_P(
                    torch.LongTensor([user_id]),
                    torch.LongTensor([exer_id]),
                    torch.LongTensor([knowledge_emb.loc[exer_id]])
                )
                possible_dict[user_id + 1, exer_id + 1] = status.tolist()[0]
        return possible_dict

    def get_nn_layer_params(self, device: str = "cpu") -> dict:
        """Extract trained neural network layer parameters.

        Returns
        -------
        dict
            Weights and biases for all three PosLinear layers.
        """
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
