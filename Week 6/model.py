import torch
import torch.nn as nn

class ParameterizedLRClassifier(nn.Module):
    def __init__(self, input_dim=27):
        super().__init__()
        # 3 hidden layers of 128 neurons each with GELU activation
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)