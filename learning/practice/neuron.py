class Neruon:
    def __init__(self):
        self.w =0.5
        self.b =1
    def forward(self,x):
        return self.w*x + self.b

n =Neruon()
n.b=3
print(n.w)
print(n.forward(2))

            