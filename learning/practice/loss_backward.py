import torch 
x= torch.tensor(3.0)
y =torch.tensor(5.0)
w =torch.tensor(0.5 , requires_grad =True)
b =torch.tensor(1.0 ,requires_grad =True)
y_hat =w*x+b
loss = (y_hat- y)**2
loss.backward()

print(loss)
print(w.grad)
print(b.grad)