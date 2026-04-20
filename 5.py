import torch
import torch.optim as optim
import torch.nn as nn

# 100 Tane Rastgele Veri Oluştur
# Bu verilerin yarısı negatif yarısı pozitif olur
# Ortalaması 0, standart sapması 1 (sayıların toplamı 0 ve sayılar 0 a yakın olur)
x_train = torch.randn(100, 1, device="cuda") * 10 #0 - 10 arası metrekareler
gurultu = torch.randn(100, 1, device="cuda") * 2 #Fiyatlardaki küçük oynamalar
y_train = 5 * x_train + gurultu

model = nn.Linear(1,1).to("cuda")
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr = 0.001) # Düşük lr sağlam öğrenme

# Eğitim
for epoch in range(500):
    y_tahmin = model(x_train)
    loss = criterion(y_tahmin, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}: Ortalama Hata (Loss) = {loss.item():.4f}")

w = model.weight.item()
print(f"\n Modelin bulduğu ortalama ağırlık (w): {w:.4f}")
print(" Gerçek kuralımız 5.0 idi. Model gürültüye rağmen ne kadar yaklaşmış?")
