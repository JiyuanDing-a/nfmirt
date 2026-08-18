import torch
import torch.nn as nn

from .layers import PosLinear


class Net(nn.Module):
    """Monotonic neural-network response model for multidimensional IRT.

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
        super().__init__()

        self.a = nn.Embedding(self.emb_num, self.stu_dim)
        self.b = nn.Embedding(self.exer_n, 1)

        self.prednet_full3 = PosLinear(self.prednet_input_len, 1)
        self.prednet_full33 = PosLinear(1, 1)
        self.prednet_full333 = PosLinear(1, 1)

        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)

    def constrained_theta(self, user_id: torch.Tensor) -> torch.Tensor:
        """Return bounded student abilities on the model's reporting scale."""
        return torch.tanh(self.a(user_id)) * 4.0

    def item_embedding(self, exer_id: torch.Tensor) -> torch.Tensor:
        """Return bounded item embeddings before the item-side projection."""
        return torch.tanh(self.b(exer_id)) * 4.0

    def effective_difficulty(self, exer_id: torch.Tensor) -> torch.Tensor:
        """Return the difficulty value that enters the response function."""
        return self.prednet_full33(self.item_embedding(exer_id))

    def logits(
        self,
        user_id: torch.Tensor,
        exer_id: torch.Tensor,
        kn_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Compute response logits using the same path for every public API."""
        theta = self.prednet_full3(self.constrained_theta(user_id) * kn_emb)
        difficulty = self.effective_difficulty(exer_id)
        return self.prednet_full333(theta - difficulty).view(-1)

    def forward(
        self,
        user_id: torch.Tensor,
        exer_id: torch.Tensor,
        kn_emb: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(self.logits(user_id, exer_id, kn_emb))

    def get_alpha_status(self, user_id: torch.Tensor) -> torch.Tensor:
        """Compatibility wrapper for reported ability estimates."""
        return self.constrained_theta(user_id).detach()

    def get_exer_status(self, exer_id: torch.Tensor) -> torch.Tensor:
        """Compatibility wrapper for effective difficulty estimates."""
        return self.effective_difficulty(exer_id).detach()

    def get_P(
        self,
        user_id: torch.Tensor,
        exer_id: torch.Tensor,
        kn_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Return probabilities from the exact model used during training."""
        return self.forward(user_id, exer_id, kn_emb)

    def get_theta_mean(self, user_ids: torch.Tensor = None) -> torch.Tensor:
        """Return each dimension's mean over all or selected unique students."""
        if user_ids is None:
            theta = torch.tanh(self.a.weight) * 4.0
        else:
            theta = self.constrained_theta(torch.unique(user_ids))
        return theta.mean(dim=0)
