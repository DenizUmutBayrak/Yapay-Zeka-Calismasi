import torch

# Verilerimiz (Requires_grad gerekmez çünkü x sabit)
x = torch.tensor([2.0], device = "cuda")
y_gercek = torch.tensor([10.0], device = "cuda")
learning_rate = 0.01

#Ağırlığımız ( Türev takibi şart )
w = torch.tensor([3.0], device = "cuda", requires_grad = True)

for epoch in range(100):
    # 1. Tahmin (Forward Pass)
    y_tahmin = w*x

    # 2. Hata Hesabı
    loss = (y_tahmin - y_gercek)**2

    # 3. Otomatik Türev (Backward Pass)
    loss.backward() #Requires grad i True olan bütün değişkenlerin türevini alır

    with torch.no_grad():
        w -= learning_rate * w.grad
        w.grad.zero_()

    if epoch % 10 == 0:
        print(f"Adım {epoch}: w = {w.item():.4f}, Loss = {loss.item():.4f}")

print(f"\nFinal Ağırlığı w: {w.item():.4f}")

