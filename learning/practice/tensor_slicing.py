import torch
x = torch.randn(100, 5)
print(x[5])
print(x[:, 3])
print(x[20:50])
print(x[:, 1:3])