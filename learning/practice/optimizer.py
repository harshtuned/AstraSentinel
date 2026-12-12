import torch 
x =torch.tensor(2.0)
y=torch.tensor(5.0)

w =torch.tensor(0.5 , requires_grad =True)
b =torch.tensor(1.0 , requires_grad = True)

optimizer = torch.optim.SGD([w,b], lr =0.1)

y_hat = w*x+b
loss= (y_hat - y) **2
loss.backward()
print(w.grad)

