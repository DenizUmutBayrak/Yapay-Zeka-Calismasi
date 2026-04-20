import numpy

#Verilerimiz
x = 2.0
y_gerçek = 10.0
w = 3.0
alpha = 0.001 #Öğrenme Oranı

#Mean Squared Error
y_tahmin = w * x
loss = (y_tahmin - y_gerçek)**2

#Gradient ( Türev )
gradient = 2*(y_tahmin - y_gerçek)*x

# Gradient Descent ( Ağırlık Güncelleme )
w = w - alpha*gradient

print(w)

for i in range(22):
    y_tahmin = w*x
    gradient = 2*(y_tahmin - y_gerçek)*x
    w = w - alpha*gradient
print(w)