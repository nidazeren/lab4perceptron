import warnings
warnings.filterwarnings("ignore")
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# --- VERİ SETİNİ HAZIRLAMA ---
data = load_wine()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ölçeklendirme işlemi
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- TÜM DENEYLERİ TANIMLAMA ---
# Format: "Deney Adı": (Model Nesnesi, Standardize_Veri_Kullanılsın_mı_Mantıksal_Değeri)
deneyler = {
    "1. Ham Veri": (MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42), False),
    "2. Standardize Veri": (MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42), True),
    "3. Sigmoid": (MLPClassifier(hidden_layer_sizes=(10,), activation='logistic', max_iter=1000, random_state=42), True),
    "4. ReLU": (MLPClassifier(hidden_layer_sizes=(10,), activation='relu', max_iter=1000, random_state=42), True),
    "5. LR = 1.0": (MLPClassifier(hidden_layer_sizes=(10,), learning_rate_init=1.0, max_iter=1000, random_state=42), True),
    "6. LR = 0.001": (MLPClassifier(hidden_layer_sizes=(10,), learning_rate_init=0.001, max_iter=1000, random_state=42), True),
    "7. LR = 1e-7": (MLPClassifier(hidden_layer_sizes=(10,), learning_rate_init=1e-7, max_iter=1000, random_state=42), True)
}

print(f"{'Deney Adı':<25} | {'Accuracy':<10} | {'F1-Score':<10}")
print("-" * 52)

# Confusion Matrix'leri görselleştirmek için figür (3 satır x 3 sütun)
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
axes = axes.flatten()

# Her bir deneyi sırasıyla çalıştır, metrikleri hesapla ve çizdir
for i, (isim, (model, is_scaled)) in enumerate(deneyler.items()):
    
    # İlgili deneye göre ham veya standardize veri seçimi
    tr_data = X_train_scaled if is_scaled else X_train
    te_data = X_test_scaled if is_scaled else X_test
    
    # Modeli eğitme ve tahmin yaptırma
    model.fit(tr_data, y_train)
    y_pred = model.predict(te_data)
    
    # Metrikleri hesaplama
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    # Sonuçları konsola yazdırma
    print(f"{isim:<25} | {acc:<10.4f} | {f1:<10.4f}")
    
    # İlgili subplot üzerine Confusion Matrix çizdirme
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=data.target_names, yticklabels=data.target_names, 
                ax=axes[i], cbar=False)
    axes[i].set_title(isim)
    axes[i].set_xlabel("Tahmin Edilen")
    axes[i].set_ylabel("Gerçek Değer")

# Toplam 7 deneyimiz var, 9 alt grafik alanımız olduğu için boş kalanları (8 ve 9) gizliyoruz
for j in range(len(deneyler), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()