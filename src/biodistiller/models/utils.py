import torch
import torch.nn as nn

class ExpActivation(nn.Module):
    def forward(self, x):
        return torch.exp(x)

class Unsqueeze(nn.Module):
    def forward(self, x):
        return x.unsqueeze(-1)