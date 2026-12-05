import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

CSV = "gesture_features.csv"
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]
SEED = 42

df = pd.read_csv(CSV)
# to_numpy: ubah ke array NumPy biasa (menghindari masalah format Arrow di pandas baru)
X = df.drop(columns=["label"]).to_numpy(dtype=float)
y = df["label"].to_numpy(dtype=object)
print("Jumlah data per kelas:")
print(df["label"].value_counts().to_string(), "\n")

# 80% latih, 20% uji, proporsi kelas dijaga sama
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
print(f"Data latih: {len(X_train)}, data uji: {len(X_test)}\n")

# Evaluasi berbagai nilai K
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results = []
for k in K_VALUES:
    knn = KNeighborsClassifier(n_neighbors=k)
    cv_acc = cross_val_score(knn, X_train, y_train, cv=cv).mean()
    knn.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, knn.predict(X_test))
    results.append({"K": k, "akurasi_CV_5fold": cv_acc, "akurasi_uji": test_acc})

res = pd.DataFrame(results)
print(res.round(4).to_string(index=False))
res.to_csv("hasil_k.csv", index=False)

# K terbaik dipilih dari akurasi cross-validation (data latih saja), bukan dari data uji
best_k = int(res.loc[res["akurasi_CV_5fold"].idxmax(), "K"])
print(f"\nK terbaik (berdasarkan CV): {best_k}\n")

# Grafik akurasi vs K
plt.figure(figsize=(7, 4))
plt.plot(res["K"], res["akurasi_CV_5fold"], marker="o", label="CV 5-fold (latih)")
plt.plot(res["K"], res["akurasi_uji"], marker="s", label="Data uji")
plt.axvline(best_k, color="gray", linestyle="--", label=f"K terbaik = {best_k}")
plt.xlabel("Nilai K")
plt.ylabel("Akurasi")
plt.title("Akurasi KNN terhadap nilai K")
plt.xticks(K_VALUES)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("akurasi_vs_k.png", dpi=150)
plt.close()

# Evaluasi lengkap dengan K terbaik
best = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
pred = best.predict(X_test)
print(f"Akurasi data uji (K={best_k}): {accuracy_score(y_test, pred):.4f}\n")
report = classification_report(y_test, pred, digits=3)
print(report)
with open("laporan_klasifikasi.txt", "w", encoding="utf-8") as f:
    f.write(f"K = {best_k}\nAkurasi uji = {accuracy_score(y_test, pred):.4f}\n\n{report}")
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, ax=ax, cmap="Blues", colorbar=False
)
ax.set_title(f"Confusion matrix (K={best_k})")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

# Model akhir dilatih dengan SEMUA data, disimpan untuk aplikasi webcam
final = KNeighborsClassifier(n_neighbors=best_k).fit(X, y)
joblib.dump(final, "knn_model.joblib")
print("Tersimpan: hasil_k.csv, akurasi_vs_k.png, confusion_matrix.png, laporan_klasifikasi.txt, knn_model.joblib")
