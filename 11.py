import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler #Sıkıştırma Aracı
from sklearn.model_selection import train_test_split
import torch.optim as optim

# Excel Dosyasını Okuma
# read_excel komutu  doğrudan .xlsx dosyasını açar
df = pd.read_excel("11.xlsx")

#Hızlı çalışmak için CSV olarak yedekle
df.to_csv("11_temiz_veriler.csv", index=False)

# Veri Kontrolü
print("---Excel Verileri Yüklendi---")
print(df.head())#ilk 5 satırı gösterir
print("-" * 30)

#Veriyi Tensör'e Çevirme
#Giriş özellikleri x ve hedef y
X = df[['Metrekare', 'Oda Sayısı', 'Bina Yaşı']].values
y = df['Fiyat Kategorisi'].values

#Veriyi 2 ye Böl %80 eğitim %20 Test
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size = 0.2, random_state=42
)

#Normalizasyon
scaler = MinMaxScaler()
X_train_olcekli = scaler.fit_transform(X_train_raw) #Değerler 0 la 1 arasına sıkıştırıldı
X_test_olcekli = scaler.transform(X_test_raw)

#GPU'ya Gönderme

#Eğitim
x_train = torch.tensor(X_train_olcekli, dtype = torch.float32).to("cuda")
y_train = torch.tensor(y_train_raw, dtype = torch.long).to("cuda")

#Test
x_test = torch.tensor(X_test_olcekli, dtype = torch.float32).to("cuda")
y_test = torch.tensor(y_test_raw, dtype = torch.long).to("cuda")

print(f"--- Veri Hazırlığı Tamam ---")
print(f"Eğitim Verisi Sayısı: {len(x_train)}")
print(f"Test Verisi Sayısı: {len(x_test)}")
print("-" * 30)

#TEST
yeni_ev = [[150, 3, 10]]
yeni_ev_olcekli = scaler.transform(yeni_ev)
print(f"Orijinal ev: {yeni_ev}")
print(f"Küçültülmüş Hali: {yeni_ev_olcekli}")

class DerinModel(nn.Module):
    def __init__(self):
        super(DerinModel, self).__init__()
        self.katman1 = nn.Linear(3,64)
        self.katman2 = nn.Linear(64,32)
        self.cikis = nn.Linear (32,3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.katman1(x))
        x = self.relu(self.katman2(x))
        x = self.cikis(x)
        return x
    
model = DerinModel().to("cuda")
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

#Eğitim Döngüsü
for epoch in range(1001):
    model.train() #Modeli Eğitim Moduna al

    y_pred = model(x_train)
    train_loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    train_loss.backward()
    optimizer.step()

    #Test
    model.eval() # Test Moduna Alma 
    with torch.no_grad():
        test_pred = model(x_test)
        test_loss = criterion(test_pred, y_test)

    if epoch%100 == 0:
        print(f"Epoch: {epoch}| Train Loss: {train_loss.item():.4f}, | Test Loss: {test_loss.item():.4f}")

# Modeli Kaydetme (Ağırlıkları)
torch.save(model.state_dict(), "ev_modeli.pth")
print("---Model başarıyla 'ev_modeli.pth' olarak kaydedildi")