import torch
import torch.nn as nn
import torch.optim as optim

#Verilerimiz
x_train = torch.randn(2000,3, device="cuda")
fiyatlar = (10*x_train[:,0:1] + 50*x_train[:,1:2] - 5*x_train[:,2:3]) + 100
fiyatlar += torch.randn(2000, 1, device="cuda")

y_train = torch.zeros(2000,dtype = torch.long, device="cuda")
for i in range(2000):
    f = fiyatlar[i].item()
    if f < 90: y_train[i] = 0
    elif f < 150: y_train[i] = 1
    else: y_train[i] = 2

class DerinModel(nn.Module):
    def __init__(self):
        super(DerinModel, self).__init__()
        #Katmanlar
        self.katman1 = nn.Linear(3, 64)
        self.katman2 = nn.Linear(64,32)
        self.cikis = nn.Linear(32,3)

        self.relu = nn.ReLU()
        

    def forward(self,x):
        #Veri katmanlar arasından akıyor
        x = self.relu(self.katman1(x))
        x = self.relu(self.katman2(x))
        x = self.cikis(x)
        return x

model = DerinModel().to("cuda")

#Eğitim
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

for epoch in range(1500):
    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch %100 == 0:
        print(f"Epoch: {epoch}| Kayıp: {loss.item():.4f}")

model.eval() # Modeli değerlendirme moduna al
with torch.no_grad():
    tum_tahminler = model(x_train) # 2000 ev için de tahmin al
    en_iyi_tahminler = torch.argmax(tum_tahminler, dim=1) # En yüksek olasılıklı sınıfı seç
    
    # Tahminler gerçek değerlere (y_train) eşit mi?
    dogru_sayisi = (en_iyi_tahminler == y_train).sum().item()
    basari_orani = (dogru_sayisi / 2000) * 100
    
    print(f"\n--- Modelin Başarı Karnesi ---")
    print(f"Toplam Veri: 2000")
    print(f"Doğru Tahmin: {dogru_sayisi}")
    print(f"Başarı Oranı: %{basari_orani:.2f}")

# Test 
test_ev = torch.tensor([[5.0, 10.0, -2.0]], device = "cuda")
model.eval()
with torch.no_grad():
    sonuc = model(test_ev)
    sonuc = torch.softmax(sonuc, dim = 1)

    karar = torch.argmax(sonuc).item()
    siniflar = ["Ekonomik", "Standart", "Lüks"]
    print(f"\n Olasılıklar: Eko: %{sonuc[0,0]*100:.2f}, Std %{sonuc[0,1] * 100:.2f}, Lüks: % {sonuc[0,2]* 100:.2f}")
    print(f"Modelin kararı {siniflar[karar]}")
