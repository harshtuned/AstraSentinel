import torch
import torch.nn as nn

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def forward(self, x):
        return self.layer(x)

model = TinyNet()
print(model)
print(model.layer.weight)
print(model.layer.bias)

x = torch.tensor([[2.0]])
print(model(x))