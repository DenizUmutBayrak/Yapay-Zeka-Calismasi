import torch 
import torch.nn as nn
import torch.optim as optim

#Verilerimiz
x_train = torch.randn(1000, 3, device="cuda")

y_true = (10*x_train[:,0:1]**2 + (50*x_train[:,1:2]) + (-5*x_train[:,2:3]))+100
y_true += torch.randn(1000, 1, device="cuda")*2 #gürültü

#Derin Model 
class EvFiyatModeli(nn.Module):
    def __init__(self):
        super(EvFiyatModeli, self).__init__()

        #İlk katman 3 giriş -> 16 gizli nöron
        self.katman1 = nn.Linear(3,16)

        #Aktivasyon: Karar Verme Mekanizması
        self.relu = nn.ReLU()

        #İkinci Katman: 16 gizli nöron -> 1 çıkış
        self.katman2 = nn.Linear(16,1)

    def forward(self, x):
        x = self.katman1(x)
        x = self.relu(x) #Negatifleri sıfırla pozitifleri bırak
        x = self.katman2(x)
        return x

#Modeli oluştur GPU ya gönder
model = EvFiyatModeli().to("cuda")

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

#Eğitim Döngüsü
print("Eğitim Başlıyor")
for epoch in range(2000):
    y_pred = model(x_train)
    loss = criterion(y_pred, y_true)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch:4d}| Loss: {loss.item():.4f}")

# Test
test_ev = torch.tensor([1.5, 2.0, -1.0], device="cuda")
model.eval()
with torch.no_grad():
    tahmin = model(test_ev)

print(f"\nTest Evi Tahmini: {tahmin.item():.4f}")
print("Beklenen yaklaşık: 225.5")
