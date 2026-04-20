import torch    
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# Görüntüyü Hazırlama (Transforms)
# Resimleri tensöre çeviriyoruz ve -1 ile +1 arasına normalize ediyoruz
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Veri setini indirme
# MNIST: El yazısı rakamlar seti

train_set = torchvision.datasets.MNIST(root = "./data", train = True, download = True, transform = transform)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=4, shuffle=True)

test_set = torchvision.datasets.MNIST(root = "./data", train = False,download = True, transform = transform )
test_loader = torch.utils.data.DataLoader(test_set, batch_size = 4, shuffle = True)


class RakamTanimaModeli(nn.Module):
    def __init__(self):
        super(RakamTanimaModeli, self).__init__()

        #büyüteç1 :1 kanal giriş -> 32 özellik yakala
        self.conv1 = nn.Conv2d(1,32, kernel_size = 3)
        self.pool = nn.MaxPool2d(2, 2)

        #büyüteç2 : 32 Özellik -> 64 Karmaşık özellik
        self.conv2 = nn.Conv2d(32,64, kernel_size = 3)

        #Son Karar Katmanları
        #64 Kanal 5x5 boyutundaki son resim parçası
        self.fc1 = nn.Linear(64*5*5, 128)
        self.fc2 = nn.Linear(128,10) # 10 rakam

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))#Evrişim + Aktivasyon + Havuzlama
        x = self.pool(F.relu(self.conv2(x)))

        x = x.view( -1, 64 * 5 * 5) #Resmi düzleştir Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x



# Birkaç resme göz atalım
dataiter = iter(train_loader)
resimler, etiketler = next(dataiter)

plt.imshow(resimler[0].numpy().squeeze(), cmap = "gray")
plt.title(f"Bu bir: {etiketler[0].item()}")
plt.show()

#Modeli GPU ya Gönderme
model = RakamTanimaModeli().to("cuda")

#Hata Fonksiyonu (Öğretmen)
criterion = nn.CrossEntropyLoss()

#Optimizasyon (Antrenör)
optimizer = optim.Adam(model.parameters(), lr = 0.001)

epochs = 5
for epoch in range(epochs):
    running_loss = 0.0 # Her turda hatayı takip etmek için
    
    for i, data in enumerate(train_loader, 0):
        #inputs: Resimler, labels: Rakamın Gerçek değeri
        inputs, labels = data[0].to("cuda"), data[1].to("cuda")

        optimizer.zero_grad() #Gradyan sıfırlama

        outputs = model(inputs) #İleri Besleme/Tahmin

        loss = criterion(outputs, labels) #Tahmin Gerçek Farkı

        loss.backward() #Geriye Yayılım

        optimizer.step() #Ağırlıkları Güncelle

        running_loss += loss.item() #İstatistik Güncellemesi

        if i % 2000 == 1999:
            print(f"{epoch + 1}, {i+ 1:5d}; Loss: {running_loss / 2000:.3f}")
            running_loss = 0.0

print("Eğitim Bitti")

model.eval()

#Rastgele bir grup resim alalım
data_iter = iter(test_loader)
images, labels = next(data_iter)

#Resimleri GPU ya gönderip tahminde bulunalım
outputs = model(images.to("cuda"))
_, predicted = torch.max(outputs, 1) #en yüksek skorlu rakamı seç

#Görsel Olarak Göster
fig = plt.figure(figsize=(10,4))
for i in range(4):
    ax = fig.add_subplot(1, 4, i+1, xticks = [], yticks = []  )
    # Resmi geri dönüştür(Normalizeden çıkar)
    img = images[i] / 2 + 0.5
    plt.imshow(img.numpy().squeeze(), cmap='gray')

    #Tahmin Doğru mu? 
    color = "green" if predicted[i] == labels[i] else "red"
    ax.set_title(f"Tahmin: {predicted[i].item()} \n Gerçek: {labels[i].item()}", color = color)

plt.show()

correct = 0
total = 0
with torch.no_grad():
    for data in test_loader:
        images, labels = data[0].to("cuda"), data[1].to("cuda")
        outputs = model(images)
        _,predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f"10.000 Test Resmi Üzerindeki Doğruluk: % {100 * correct / total:.2f}")