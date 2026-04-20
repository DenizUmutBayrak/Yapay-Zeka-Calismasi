import torch 
import torch.nn as nn
import torch.optim as optim

#Verilerimiz
x = torch.tensor([2.0], device = "cuda")
y_gerçek = torch.tensor([10.0], device = "cuda")

#Model Tanımı (Linear Katman)
#in_features 1 giriş(x), out_features 1 çıkış(y)
model = nn.Linear(in_features = 1, out_features = 1).to("cuda")

#Hata Fonksiyonu ve Güncelleyici
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

print("Başlangıç Ağırlığı (w):", model.weight.item())
print("Başlangıç Sapması (b):", model.bias.item())

#Eğitim Döngüsü
for epoch in range(100):

    #Modeli Çalıştırır 
    y_tahmin = model(x)

    loss = criterion(y_tahmin, y_gerçek)

    optimizer.zero_grad()
    loss.backward

    optimizer.step() #w = w - lr * grad

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

print(f"\nModelin Tahmini (x=2 için): {model(x).item():.4f}")
