import torch
import torch.nn as nn
import torch.optim as optim

# Veri Hazırlığı (1000 Ev, 3 Farklı Özellik)
# Her satır 1 ev her sütun 1 özellik
x_train = torch.randn(1000, 3, device="cuda")

# Gerçek kuralımızla y_train i oluşturalım
# x[:, 0] = Metrekare
# x[:, 1] = Oda Sayısı
# x[:, 2] = Bina Yaşı

# 0:1 şeklinde yazmazsak çıktı tek boyuta düşer . Böyle ise [1000,1] gibi olur
y_true = (10 * x_train[:, 0:1]) + (50 * x_train[:, 1:2]) + (-5 * x_train[:, 2:3]) + 100
y_true += torch.randn(1000, 1, device="cuda")*2 #gürültü

#Çok boyutlu yani girişli model için input kısmını artırdık
model = nn.Linear(3,1).to("cuda")

#Araçlar
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr = 0.01)

#Eğitim
for epoch in range(1000):
    y_pred = model(x_train)
    loss = criterion(y_pred,y_true)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

print("\n Modelin bulduğu ağırlıklar (w1, w2, w3): ")
print(model.weight.data)
print(f"Modelin bulduğu sabit fiyat (b): {model.bias.data.item():.4f}")

# Test verisi: 1.5 metrekare, 2 oda, -1 yaş (Örnektir)
yeni_ev = torch.tensor([[1.5, 2.0, -1.0]], device="cuda")

model.eval() # Modeli test moduna al
with torch.no_grad():
    tahmin = model(yeni_ev)

print(f"\nYeni Ev İçin Fiyat Tahmini: {tahmin.item():.4f}")

# Manuel Kontrol (Kuralımız: 10*1.5 + 50*2 + (-5*-1) + 100)
# 15 + 100 + 5 + 100 = 220 olmalı.