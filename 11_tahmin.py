import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 1. MODEL MİMARİSİ (Kafatasını oluşturuyoruz)
# Eğitim dosyasındaki mimarinin BİREBİR aynısı olmalı.
class DerinModel(nn.Module):
    def __init__(self):
        super(DerinModel, self).__init__()
        self.katman1 = nn.Linear(3, 64)
        self.katman2 = nn.Linear(64, 32)
        self.cikis = nn.Linear(32, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.katman1(x))
        x = self.relu(self.katman2(x))
        x = self.cikis(x)
        return x

# 2. MODELİ OLUŞTUR VE BEYNİ (AĞIRLIKLARI) YÜKLE
model = DerinModel().to("cuda")
# 'ev_modeli.pth' dosyasının bu kodla aynı klasörde olduğundan emin ol
model.load_state_dict(torch.load("ev_modeli.pth", weights_only=True))
model.eval() # Modeli tahmin (değerlendirme) moduna aldık

# 3. SCALER (ÖLÇEKLENDİRİCİ) HAZIRLIĞI
# Önemli: Modeli eğitirken kullandığın verilerin sınırlarını scaler'a tekrar öğretmeliyiz
df = pd.read_excel("11.xlsx")
X_raw = df[['Metrekare', 'Oda Sayısı', 'Bina Yaşı']].values
scaler = MinMaxScaler()
scaler.fit(X_raw) # Sınırları (Max-Min) tekrar öğrendi

print("--- Yapay Zeka Hazır! ---")

# 4. KULLANICIDAN VERİ ALMA VE TAHMİN
try:
    m2 = float(input("Evin metrekaresini girin: "))
    oda = float(input("Oda sayısını girin: "))
    yas = float(input("Bina yaşını girin: "))

    # Gelen veriyi önce listeye, sonra scaler ile 0-1 arasına alıyoruz
    yeni_ev = [[m2, oda, yas]]
    yeni_ev_olcekli = scaler.transform(yeni_ev)

    # Tensor'e çevirip GPU'ya gönderiyoruz
    girdi_tensor = torch.tensor(yeni_ev_olcekli, dtype=torch.float32).to("cuda")

    # TAHMİN ANI
    with torch.no_grad():
        cikti = model(girdi_tensor)
        ihtimaller = torch.softmax(cikti, dim=1)
        karar = torch.argmax(ihtimaller).item()

    siniflar = ["Ekonomik", "Standart", "Lüks"]
    print(f"\nSonuç: Bu ev %{ihtimaller[0, karar]*100:.2f} ihtimalle {siniflar[karar]}!")

except Exception as e:
    print(f"Bir hata oluştu: {e}")