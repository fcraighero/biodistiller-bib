import torch.nn as nn

from .base import BaseModel
from .utils import ExpActivation, Unsqueeze


class ExplaiNN(BaseModel):
    def __init__(
        self,
        num_classes: int,
        task_name: str | None = None,
        vocab_size: int = 6,
        seed: int | None = None,
        embedding_dim: int = 32,
        num_cnns: int = 64,
        name: str = "explainn",
    ):
        super(ExplaiNN, self).__init__(num_classes=num_classes)

        self.task_name = task_name
        self.vocab_size = vocab_size
        self.seed = seed
        self.embedding_dim = embedding_dim
        self.name = name

        filter_size = 19
        pool_size = 7
        pool_stride = 7
        adaptive_pool_size = 143

        self.num_cnns = num_cnns
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)

        self.cnn_model = nn.Sequential(
            nn.Conv1d(in_channels=embedding_dim * num_cnns, out_channels=1 * num_cnns,
                      kernel_size=filter_size, groups=num_cnns),
            nn.BatchNorm1d(num_cnns),
            ExpActivation(),
            nn.MaxPool1d(pool_size, pool_stride),
            nn.Flatten(),
            Unsqueeze(),

            nn.Conv1d(in_channels=adaptive_pool_size * num_cnns, out_channels=100 * num_cnns,
                      kernel_size=1, groups=num_cnns),
            nn.BatchNorm1d(100 * num_cnns, 1e-05, 0.1, True),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Conv1d(in_channels=100 * num_cnns, out_channels=1 * num_cnns,
                      kernel_size=1, groups=num_cnns),
            nn.BatchNorm1d(1 * num_cnns, 1e-05, 0.1, True),
            nn.ReLU(),
            nn.Flatten(),
        )

        self.logits = nn.Linear(num_cnns, num_classes)

    @property
    def hidden_features_size(self):
        return self.num_cnns

    def encoder(self, x):
        x = self.embeddings(x)
        x = x.transpose(1, 2)
        
        x = x.repeat(1, self.num_cnns, 1)
        cnn_output = self.cnn_model(x)
        return cnn_output
