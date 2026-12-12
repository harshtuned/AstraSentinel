import torch
torch.manual_seed(42)
d = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
a= torch.zeros(2,3)
b= torch.ones(2,3)
c =torch.randn(2,3)
print (a)
print (b)
print (c)
