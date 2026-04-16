import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_scaled = StandardScaler().fit_transform(X_train)

lrs = [1.0, 0.001, 1e-7]
models = {}

plt.figure(figsize=(8, 5))
for lr in lrs:
    model = MLPClassifier(hidden_layer_sizes=(10,), learning_rate_init=lr, max_iter=500, random_state=42)
    model.fit(X_train_scaled, y_train)
    plt.plot(model.loss_curve_, label=f"LR = {lr}")

plt.title("Loss Eğrisi: Farklı Öğrenme Oranları (Learning Rate)")
plt.xlabel("İterasyon")
plt.ylabel("Loss")
plt.ylim(0, 2) # Grafiği daha net görmek için y eksenini sınırlandırdık
plt.legend()
plt.grid()
plt.show()