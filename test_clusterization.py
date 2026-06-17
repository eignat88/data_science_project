import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import joblib
import json
import os
import time

DATA_PATH = "Data_alk_let.csv"
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"
SAMPLE_SIZE = 10000

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("ТЕСТОВЫЙ ЗАПУСК КЛАСТЕРИЗАЦИИ")
print("=" * 60)

# 1. Загрузка
print("\n[1] Загрузка данных...")
df_full = pd.read_csv(DATA_PATH, sep=';', encoding='utf-8-sig', low_memory=False)
print(f"  Всего строк: {len(df_full)}")

# Берем выборку для теста
if len(df_full) > SAMPLE_SIZE:
    df = df_full.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)
    print(f"  Выборка для теста: {len(df)} строк")
else:
    df = df_full

# 2. Предобработка
print("\n[2] Предобработка...")
df_clean = df.copy()

# Заполнение пропусков
for col in ['InputBlockingCauseId', 'OutputBlockingCauseId']:
    df_clean[col] = df_clean[col].fillna('')

# Кодирование категорий
cat_cols = ['LocationType', 'InventLocationId']
le_dict = {}
for col in cat_cols:
    if col in df_clean.columns:
        le = LabelEncoder()
        df_clean[col + '_enc'] = le.fit_transform(df_clean[col].astype(str))
        le_dict[col] = le

# Числовые признаки
num_cols = ['Volume', 'Height', 'AvailPhysical', 'PhysicalInvent', 'ReservPhysical', 'ReservOrdered']
available_num = [c for c in num_cols if c in df_clean.columns]

scaler = StandardScaler()
df_clean[available_num] = scaler.fit_transform(df_clean[available_num].fillna(0))

# Формирование матрицы признаков
feature_cols = available_num + [c + '_enc' for c in cat_cols if c in df_clean.columns] + ['IsBlocked']
X = df_clean[feature_cols].fillna(0)
print(f"  Признаков: {len(feature_cols)}")
print(f"  Матрица: {X.shape}")

# 3. Поиск оптимального K
print("\n[3] Поиск K (Elbow + Silhouette)...")
K_range = range(2, 8)
inertias = []
sil_scores = []
for k in K_range:
    t0 = time.time()
    km = KMeans(n_clusters=k, random_state=42, n_init=3, max_iter=100)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, labels, sample_size=min(5000, len(X))))
    print(f"  K={k}: inertia={km.inertia_:.0f}, silhouette={sil_scores[-1]:.4f} ({time.time()-t0:.1f}s)")

best_k = list(K_range)[np.argmax(sil_scores)]
print(f"  Лучший K: {best_k}")

# 4. K-Means
print("\n[4] K-Means финальная модель...")
t0 = time.time()
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=5, max_iter=200)
labels_km = kmeans.fit_predict(X)
print(f"  Время: {time.time()-t0:.1f}s")
print(f"  Silhouette: {silhouette_score(X, labels_km):.4f}")
print(f"  Davies-Bouldin: {davies_bouldin_score(X, labels_km):.4f}")
print(f"  Calinski-Harabasz: {calinski_harabasz_score(X, labels_km):.4f}")

# 5. Сохранение
print("\n[5] Сохранение...")
df_clean['Cluster'] = labels_km
df_clean.to_csv(f"{OUTPUT_DIR}/test_clustered.csv", index=False, sep=';')
joblib.dump(kmeans, f"{MODEL_DIR}/kmeans_test.pkl")
joblib.dump(scaler, f"{MODEL_DIR}/scaler_test.pkl")
joblib.dump(le_dict, f"{MODEL_DIR}/le_dict_test.pkl")

# 6. Рекомендации
print("\n[6] Рекомендации:")
for c in range(best_k):
    mask = labels_km == c
    count = mask.sum()
    avg_vol = df_clean.loc[mask, 'Volume'].mean() if 'Volume' in df_clean.columns else 0
    avg_avail = df_clean.loc[mask, 'AvailPhysical'].mean()
    blocked = df_clean.loc[mask, 'IsBlocked'].sum()
    print(f"  Кластер {c}: {count} ячеек, ср.объем={avg_vol:.2f}, ср.остаток={avg_avail:.2f}, заблокировано={blocked}")

print("\n" + "=" * 60)
print("ТЕСТ УСПЕШЕН!")
print("=" * 60)
