import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Sigmoid (Logistic) Modeli
mlp_sig = MLPClassifier(hidden_layer_sizes=(10,), activation='logistic', max_iter=1000, random_state=42)
mlp_sig.fit(X_train_scaled, y_train)

# ReLU Modeli
mlp_relu = MLPClassifier(hidden_layer_sizes=(10,), activation='relu', max_iter=1000, random_state=42)
mlp_relu.fit(X_train_scaled, y_train)

print(f"Sigmoid Accuracy: {accuracy_score(y_test, mlp_sig.predict(X_test_scaled)):.4f}")
print(f"ReLU Accuracy: {accuracy_score(y_test, mlp_relu.predict(X_test_scaled)):.4f}")

plt.figure(figsize=(8, 5))
plt.plot(mlp_sig.loss_curve_, label="Sigmoid")
plt.plot(mlp_relu.loss_curve_, label="ReLU")
plt.title("Loss Eğrisi: Sigmoid vs ReLU")
plt.xlabel("İterasyon")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()