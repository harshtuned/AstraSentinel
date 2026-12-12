import matplotlib.pyplot as plt

train_losses = [2.0, 1.2, 0.7, 0.4]
val_losses = [2.1, 1.3, 0.9, 1.1]

plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()