#make a NumPy array of shape (10, 3), convert it to a tensor, and print its dtype.
#  Then convert it the correct way and print the dtype again. 
# What two dtypes do you see?

import numpy as np
import torch
a = np.random.rand(10,3) #64
x = torch.tensor(a)
print(x.dtype)

y = torch.tensor(a ,dtype =torch.float32) #32
print(y.dtype)
