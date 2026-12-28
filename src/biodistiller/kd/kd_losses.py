import torch.nn as nn
import torch.nn.functional as F

from .rkd_utils import rkdAD_func


class KDLoss(nn.Module):
    """Base class for knowledge distillation losses.
    """
    student_projector_name = None
    teacher_projector_name = None
    
    def __init__(
        self,
        name: str,
        fm_name: str,
        task_name: str,
        teacher_dim: int | None = None,
        student_dim: int | None = None,
        alpha: float | None = None,
    ):
        super().__init__()
        self.name = name
        self.fm_name = fm_name
        self.task_name = task_name
        self.teacher_dim = teacher_dim
        self.student_dim = student_dim
        self.alpha = alpha

        if self.student_projector_name == "mlp":
            self._require_repr_dims()
            self.student_projector = nn.Linear(self.student_dim, self.teacher_dim)
        elif self.student_projector_name == "ortho":
            self._require_repr_dims()
            self.student_projector = nn.utils.parametrizations.orthogonal(
                nn.Linear(in_features=self.student_dim, out_features=self.teacher_dim, bias=False)
            )
        
        if self.teacher_projector_name == "layer_norm":
            self._require_repr_dims()
            self.teacher_projector = nn.LayerNorm(self.teacher_dim)

    def _require_repr_dims(self):
        if self.student_dim is None or self.teacher_dim is None:
            raise ValueError(f"{self.name} requires student_dim and teacher_dim.")

    def forward(self, student_knowledge, teacher_knowledge):

        if self.student_projector_name:
            student_knowledge = self.student_projector(student_knowledge)
        if self.teacher_projector_name:
            teacher_knowledge = self.teacher_projector(teacher_knowledge)

        return self._forward(student_knowledge, teacher_knowledge)

    def _forward(self, student_knowledge, teacher_knowledge):
        raise NotImplementedError

class VKD(KDLoss):
    kd_type = "repr"
    student_projector_name = 'ortho'
    teacher_projector_name = 'layer_norm'

    def _forward(self, feats_s, feats_t):
        return F.smooth_l1_loss(feats_s, feats_t)

class CosKD(KDLoss):
    kd_type = "repr"
    student_projector_name = 'mlp'

    def _forward(self, feats_s, feats_t): 
        cos_l = 1 - F.cosine_similarity(feats_s, feats_t).mean()
        return cos_l

class ResponseKD(KDLoss):
    kd_type = "logits"

    def __init__(self, temperature: float = 4.0, **kwargs):
        super().__init__(**kwargs)
        self.temperature = temperature

    def _forward(self, log_s, log_t):

        if self.task_name == "regression":
            return F.mse_loss(log_s.squeeze(), log_t.squeeze())
        else: 
            return F.kl_div(
                F.log_softmax(log_s / self.temperature, dim=1),
                F.softmax(log_t / self.temperature, dim=1),
                reduction='batchmean'
            ) * (self.temperature ** 2)

class RKDDA(KDLoss):
    kd_type = "repr"
    
    def _forward(self, feats_s, feats_t):
        return rkdAD_func(feats_s, feats_t)
