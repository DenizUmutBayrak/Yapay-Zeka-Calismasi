import torch 

# GPU mevcut mu kontrolü
# device = "cuda" if torch.cuda.is_available() else "cpu"

# Bir tensör oluşturalım ve GPU' ya gönderelim
# x = torch.tensor([1.0, 2.0, 3.0], device = device, requires_grad = True)

# print(f"Tensör nerede çalışıyor: {x.device}")


# Veriyi CPU'da oluştururuz (Standart)
x = torch.tensor([1.0, 2.0, 3.0]) 

# Eğer sistemde NVIDIA GPU (CUDA) varsa oraya göndeririz
if torch.cuda.is_available():
    x = x.to("cuda") 
    print("Veri artık GPU'da!")