import torch.nn as nn

from .base import BaseModel
from .utils import ExpActivation


class baselineCNN(BaseModel):
    def __init__(
        self,
        num_classes: int,
        task_name: str | None = None,
        vocab_size: int = 6,
        seed: int | None = None,
        embedding_dim: int = 32,
        first_channels: int = 256,
        first_activation: str = "exp",
        kernel_sizes: tuple[int, int, int] = (12, 12, 12),
        n_channels: tuple[int, int, int] = (128, 64, 32),
        dropout: float = 0.0,
        n_positional_pools: int = 1,
        dilations: tuple[int, int, int] = (1, 2, 4),
        name: str = "cnn",
    ):
        super(baselineCNN, self).__init__(num_classes=num_classes)
        self.task_name = task_name
        self.vocab_size = vocab_size
        self.seed = seed
        self.embedding_dim = embedding_dim
        self.first_channels = first_channels
        self.dropout = dropout
        self.n_positional_pools = n_positional_pools
        self.kernel_sizes = kernel_sizes
        self.n_channels = n_channels
        self.dilations = dilations
        self.name = name

        # === Activation ===
        if first_activation == 'relu':
            self.first_activation = nn.ReLU()
        elif first_activation == 'exp':
            self.first_activation = ExpActivation()
        else:
            raise ValueError(f"Unsupported first activation: {first_activation}")

        self.embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.cnn_model = nn.Sequential(

            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=n_channels[0],
                kernel_size=kernel_sizes[0],
                bias=True,
                padding='same',
                dilation=dilations[0]
            ),
            nn.BatchNorm1d(n_channels[0]),
            self.first_activation,
            nn.MaxPool1d(2),

            nn.Conv1d(
                in_channels=n_channels[0],
                out_channels=n_channels[1],
                kernel_size=kernel_sizes[1],
                bias=True,
                padding='same',
                dilation=dilations[1]
            ),
            nn.BatchNorm1d(n_channels[1]),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(
                in_channels=n_channels[1],
                out_channels=n_channels[2],
                kernel_size=kernel_sizes[2],
                bias=True,
                padding='same',
                dilation=dilations[2]
            ),
            nn.BatchNorm1d(n_channels[2]),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(n_positional_pools),
            nn.Flatten(),
        )

        self.pre_logits = nn.Sequential(
            nn.Linear(n_channels[2] * n_positional_pools, self.hidden_features_size),
            nn.ReLU(),
        )

        self.head()

    @property
    def hidden_features_size(self):
        return self.n_channels[2] * self.n_positional_pools

    def encoder(self, x):
        x = self.embeddings(x)
        x = x.transpose(1, 2)
        cnn_output = self.cnn_model(x)
        return self.pre_logits(cnn_output)
