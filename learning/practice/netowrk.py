#write the class for 5 inputs → hidden 3 (ReLU)
import torch
import torch.nn as nn

class FiveInputNetowrk(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(5,3)
        self.relu1 = nn.ReLU()
        self.layer2 =nn.Linear(3,1)
           #what exactly it does whyw irte sqme fuction2 times
    def forward(self,x):
        x =self.layer1(x)
        x =self.relu1(x)
        x =self.layer2(x)
       
        return x
model = FiveInputNetowrk()
x = torch.randn(4, 5)
out = model(x)
print(out.shape)        


