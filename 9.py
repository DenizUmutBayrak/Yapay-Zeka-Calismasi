import torch
import torch.nn as nn 
import torch.optim as optim

x_train = torch.randn(1000, 3, device="cuda")
fiyatlar = (10*x_train[:, 0:1] + 50*x_train[:, 1:2] - 5* x_train[:, 2:3]) + 100
fiyatlar += torch.randn(1000, 1, device="cuda")

#Üçlü Sınıflandırma
#torch.zeros ile boş bir etiket listesi oluşturuyoruz
y_train = torch.zeros(1000, dtype=torch.long, device="cuda")

for i in range(1000):
    f = fiyatlar[i].item()
    if f < 100:
        y_train[i] = 0 # Ekonomik
    elif f < 180:
        y_train[i] = 1 # Standart
    else:
        y_train[i] = 2 # Lüks

class ÇokluSiniflandirma(nn.Module):
    def __init__(self):
        super(ÇokluSiniflandirma, self).__init__()
        self.gizli = nn.Linear(3, 16)
        self.relu = nn.ReLU()
        self.cikis = nn.Linear(16,3)

        #Softmax: dim=1 demek, satır bazında olasılıkları topla ve 1 yap
        self.softmax = nn.Softmax(dim = 1)

    def forward(self, x):
        x = self.gizli(x)
        x = self.relu(x)
        x = self.cikis(x)
# CrossEntropyLoss kullanırken bazen softmaxi forward içinde yazmayız
# Çünkü Loss bunu kendi içinde yapar ama biz görmek için yazdık
        x = self.softmax(x)
        return x
    
model = ÇokluSiniflandirma().to("cuda")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1000):
    y_pred=model(x_train)
    loss = criterion(y_pred, y_train) #y_train i long bekler

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

test_ev = torch.tensor([[1.0, 1.5, 0.5]], device = "cuda")
model.eval()
with torch.no_grad():
    ihtimaller = model(test_ev)
    en_yuksek_sinif = torch.argmax(ihtimaller).item()
    siniflar = ["Ekonomik", "Standart", "Lüks"]

    print(f"Olasılıklar: Ekonomik: %{ihtimaller[0,0]*100:.2f} | Standart: %{ihtimaller[0,1]*100:.2f}Lüks: %{ihtimaller[0,2]*100:.2f}")

    print(f"Modelin Nihai Kararı: {siniflar[en_yuksek_sinif]}")
