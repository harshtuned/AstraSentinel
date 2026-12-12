#Check question: rewrite the 3-layer network (3 → 4 → 3 → 1, ReLU after each hidden layer) using nn.Sequential. 
# Write it from memory, without scrolling up.

import torch
import torch.nn as nn

class ThreeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3,4),
            nn.ReLU(),
            nn.Linear(4,3),
            nn.ReLU(),
            nn.Linear(3,1)
        )
    def forward(self,x):
        x = self.net(x)
        return x
mymodel = ThreeLayer()
x = torch.randn(2, 3)
out = mymodel(x)
print(out.shape)
