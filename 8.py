import torch    
import torch.nn as nn
import torch.optim as optim

#Verilerimiz
x_train = torch.randn(1000, 3, device="cuda")

#Kural: Fiyat Hesabı Yapalım
fiyatlar = (10*x_train[:, 0:1] + 50*x_train[:,1:2] - 5*x_train[:,2:3])+ 100
fiyatlar += torch.randn(1000, 1, device="cuda")

#Lüks mü? (Fiyatlar>150 ise 1.0 değilse 0.0)
y_train = (fiyatlar>150).float()

#Sınıflandırma Modeli
class SiniflandirmaModeli(nn.Module):
    def __init__(self):
        super(SiniflandirmaModeli, self).__init__()
        self.gizli = nn.Linear(3, 16)
        self.relu = nn.ReLU()
        self.cikis = nn.Linear(16, 1)
        #Sınıflandırma için sigmoid ekliyoruz
        self.sigmoid = nn.Sigmoid() 

    def forward(self,x):
        x = self.gizli(x)
        x = self.relu(x)
        x = self.cikis(x)
        x = self.sigmoid(x) #sonucu 0 ile 1 arasına sıkıştırır
        return x
    
model = SiniflandirmaModeli().to("cuda")

#Kayıp fonksiyonu değişti
#Sınıflandırma için "Binary Cross Entropy" (BCE) kullanılır
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

#Eğitim Döngüsü
for epoch in range(1000):
    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch: {epoch} | Hata(BCE Loss): {loss.item():.4f}")

#Test
test_ev = torch.tensor([[0.5, 0.5, 5.0]], device="cuda")
model.eval()
with torch.no_grad():
    ihtimal = model(test_ev)
    karar = "LÜKS" if ihtimal.item() > 0.5 else "EKONOMİK" 
    print(f"\nBu evin lüks olma ihtimali: %{ihtimal.item()*100:.2f}")
    print(f"Modelin kararı: {karar}")

