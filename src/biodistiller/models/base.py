import torch.nn as nn


class BaseModel(nn.Module):

    def __init__(self, num_classes: int):
        super(BaseModel, self).__init__()
        self.num_classes = num_classes
    
    @property
    def hidden_features_size(self):
        raise NotImplementedError
    
    def encoder(self, x):
        raise NotImplementedError
    
    def head(self):
        self.logits = nn.Linear(self.hidden_features_size, self.num_classes)
    
    def forward(self, x):
        embedding = self.encoder(x)
        logits = self.logits(embedding)

        if self.num_classes == 1: 
            logits = logits.squeeze() 

        return logits, embedding