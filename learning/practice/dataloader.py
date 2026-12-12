import torch
from torch.utils.data import TensorDataset, DataLoader

X = torch.randn(10, 25)
Y = torch.randn(10)

ds = TensorDataset(X, Y)

loader = DataLoader(ds, batch_size=4)

for xb, yb in loader:
    print(xb.shape, yb.shape)