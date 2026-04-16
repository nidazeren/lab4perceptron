import time
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# --- 1. AŞAMA: Veri Setinin Hazırlanması ---
data = load_wine()
X, y = data.data, data.target
# %80 eğitim, %20 test olarak ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 2. AŞAMA: Ham Veri ile Model Eğitimi ---
mlp_raw = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42)

# Eğitim süresini ölçme (Ham Veri)
baslangic_raw = time.time()
mlp_raw.fit(X_train, y_train)
bitis_raw = time.time()
sure_raw = bitis_raw - baslangic_raw

y_pred_raw = mlp_raw.predict(X_test)
acc_raw = accuracy_score(y_test, y_pred_raw)

# --- 3. AŞAMA: Standardize Veri ile Model Eğitimi ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlp_scaled = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42)

# Eğitim süresini ölçme (Standardize Veri)
baslangic_scaled = time.time()
mlp_scaled.fit(X_train_scaled, y_train)
bitis_scaled = time.time()
sure_scaled = bitis_scaled - baslangic_scaled

y_pred_scaled = mlp_scaled.predict(X_test_scaled)
acc_scaled = accuracy_score(y_test, y_pred_scaled)

# Sonuçları Yazdırma
print("--- SONUÇLAR ---")
print(f"Ham Veri Accuracy       : {acc_raw:.4f} | Eğitim Süresi: {sure_raw:.4f} saniye")
print(f"Standardize Veri Accuracy: {acc_scaled:.4f} | Eğitim Süresi: {sure_scaled:.4f} saniye")

# Loss Eğrilerini Karşılaştırma
plt.figure(figsize=(8, 5))
plt.plot(mlp_raw.loss_curve_, label="Ham Veri (Raw Data)")
plt.plot(mlp_scaled.loss_curve_, label="Standardize Veri (Scaled Data)")
plt.title("Loss Eğrisi: Ham vs Standardize Veri")
plt.xlabel("İterasyon")
plt.ylabel("Loss (Kayıp)")
plt.legend()
plt.grid()
plt.show()