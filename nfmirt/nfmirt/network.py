import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import PosLinear


class Net(nn.Module):
    """G-DINA style neural network for MIRT cognitive diagnosis.

    Parameters
    ----------
    knowledge_n : int
        Number of latent knowledge dimensions (K).
    exer_n : int
        Number of items (J).
    student_n : int
        Number of students (N).

    Architecture
    ------------
    - Student ability embedding ``a`` : (student_n, knowledge_n)
    - Item difficulty embedding ``b`` : (exer_n, 1)
    - Three PosLinear layers with non-negative weight constraints:
      prednet_full3 -> prednet_full33 -> prednet_full333
    """

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int):
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 64, 32
        super(Net, self).__init__()

        self.a = nn.Embedding(self.emb_num, self.stu_dim)
        self.b = nn.Embedding(self.exer_n, 1)

        self.prednet_full3 = PosLinear(self.prednet_input_len, 1)
        self.prednet_full33 = PosLinear(1, 1)
        self.prednet_full333 = PosLinear(1, 1)

        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)

    def forward(self, user_id, exer_id, kn_emb):
        theta = self.a(user_id)
        theta = torch.tanh(theta) * 4
        theta = theta * kn_emb
        theta = self.prednet_full3(theta)

        diff = self.b(exer_id)
        diff = torch.tanh(diff) * 4
        diff = self.prednet_full33(diff)

        p = theta - diff
        p = self.prednet_full333(p)
        output = torch.sigmoid(p)
        return output.view(-1)

    def get_alpha_status(self, user_id):
        theta = self.a(user_id)
        theta = torch.tanh(theta) * 4
        return theta.data

    def get_exer_status(self, exer_id):
        diff = torch.tanh(self.b(exer_id)) * 4
        return diff.data

    def get_P(self, user_id, exer_id, kn_emb):
        theta = self.a(user_id)
        theta = theta * kn_emb
        theta = self.prednet_full3(theta)

        diff = self.b(exer_id)

        p = theta - diff
        p = self.prednet_full333(p)
        output = torch.sigmoid(p)
        return output

    def get_theta_mean(self, user_ids, kn_emb):
        """Compute per-dimension mean of constrained theta for regularization."""
        theta = self.a(user_ids)
        theta = torch.tanh(theta) * 4
        return theta.mean()
