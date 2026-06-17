import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
import os
import time
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data_alk_let.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

OPERATIONAL_CLUSTERS = {
    0: {
        'name': 'Горячий фронт',
        'role': 'Самые доступные ячейки у фронта отбора',
        'rules': 'AX/BX хиты, монозоны, быстрый replenishment',
        'color': '#e74c3c',
    },
    1: {
        'name': 'Горячий сроковой',
        'role': 'Доступные ячейки для срокочувствительных партий',
        'rules': 'FEFO как hard rule, строгий учет партии',
        'color': '#e67e22',
    },
    2: {
        'name': 'Семейный кластер',
        'role': 'Ячейки для SKU, часто покупаемых вместе',
        'rules': 'must-link на уровне family/group, минимизация переходов',
        'color': '#f39c12',
    },
    3: {
        'name': 'Среднеоборачиваемый буфер',
        'role': 'Основная рабочая масса',
        'rules': 'BY/CY стабильные, баланс доступности и емкости',
        'color': '#3498db',
    },
    4: {
        'name': 'Холодный резерв',
        'role': 'Далекие/вместительные ячейки',
        'rules': 'CZ, редкие новинки, пополнение по потребности',
        'color': '#9b59b6',
    },
    5: {
        'name': 'Безопасность и карантин',
        'role': 'Изолированные адреса',
        'rules': 'cannot-link с общими зонами, раздельный учет',
        'color': '#95a5a6',
    },
}

def load_data(path):
    df = pd.read_csv(path, sep=';', encoding='utf-8-sig', low_memory=False)
    return df

def eda(df):
    report = {
        'shape': df.shape,
        'dtypes': {k: str(v) for k, v in df.dtypes.items()},
        'nulls': df.isnull().sum().to_dict(),
        'nulls_pct': (df.isnull().sum() / len(df) * 100).to_dict(),
        'unique_values': {col: int(df[col].nunique()) for col in df.columns},
    }
    return report

def apply_hard_constraints(df):
    """Hard constraints по документу: блокировка, безопасность, FEFO."""
    df_c = df.copy()

    df_c['is_blocked'] = ((df_c['InputBlockingCauseId'].fillna('') != '') |
                          (df_c['OutputBlockingCauseId'].fillna('') != '') |
                          (df_c['IsBlocked'] == 1)).astype(int)

    blocking_causes = df_c['InputBlockingCauseId'].fillna('') + ' ' + df_c['OutputBlockingCauseId'].fillna('')
    df_c['is_safety_blocked'] = blocking_causes.str.contains(
        'Спецячейка|Недоступно|недоступно', case=False, na=False
    ).astype(int)

    df_c['is_quarantine'] = (df_c['StoreAreaId'].fillna('').str.contains(
        'ОХР_Спец|недоступно', case=False, na=False
    ) | df_c['is_safety_blocked']).astype(int)

    df_c['fill_ratio'] = np.where(
        df_c['Volume'] > 0,
        df_c['AvailPhysical'].clip(lower=0) / df_c['Volume'].clip(lower=0.001),
        0
    )
    df_c['fill_ratio'] = df_c['fill_ratio'].clip(0, 1)

    df_c['has_reserv'] = (df_c['ReservPhysical'] > 0).astype(int)
    df_c['reserv_ratio'] = np.where(
        df_c['PhysicalInvent'] > 0,
        df_c['ReservPhysical'] / df_c['PhysicalInvent'].clip(lower=0.001),
        0
    )
    df_c['reserv_ratio'] = df_c['reserv_ratio'].clip(0, 1)

    df_c['is_empty'] = (df_c['AvailPhysical'] <= 0).astype(int)
    df_c['is_overfilled'] = (df_c['fill_ratio'] > 0.9).astype(int)

    return df_c

def assign_operational_cluster(row):
    """Назначение операционного кластера по правилам из документа."""
    if row['is_quarantine'] == 1:
        return 5
    if row['is_safety_blocked'] == 1:
        return 5

    if row['is_blocked'] == 1:
        return 4

    loc_type = row.get('LocationType', 0)

    if row['is_empty'] == 1:
        return 4

    if row['fill_ratio'] > 0.7 and row['has_reserv'] == 1:
        return 0

    if row['fill_ratio'] > 0.5 and row['reserv_ratio'] > 0.3:
        return 1

    if row['fill_ratio'] > 0.3 and loc_type in [1, 2]:
        return 2

    if row['fill_ratio'] > 0.1:
        return 3

    return 4

def build_feature_matrix(df):
    """Построение матрицы признаков для ML-кластеризации."""
    df_f = df.copy()

    for col in ['InputBlockingCauseId', 'OutputBlockingCauseId']:
        df_f[col] = df_f[col].fillna('')

    cat_cols = ['LocationType', 'InventLocationId']
    le_dict = {}
    for col in cat_cols:
        if col in df_f.columns:
            le = LabelEncoder()
            df_f[col + '_enc'] = le.fit_transform(df_f[col].astype(str))
            le_dict[col] = le

    num_cols = ['Volume', 'Height', 'AvailPhysical', 'PhysicalInvent',
                'ReservPhysical', 'ReservOrdered', 'fill_ratio', 'reserv_ratio']
    available_num = [c for c in num_cols if c in df_f.columns]

    scaler = StandardScaler()
    df_f[available_num] = scaler.fit_transform(df_f[available_num].fillna(0))

    feature_cols = available_num + [c + '_enc' for c in cat_cols if c in df_f.columns]
    feature_cols += ['is_blocked', 'is_safety_blocked', 'is_quarantine',
                     'has_reserv', 'is_empty', 'is_overfilled']
    X = df_f[feature_cols].fillna(0)
    return X, df_f, scaler, le_dict, feature_cols

def find_optimal_k(X, max_k=10, sample_size=20000):
    if len(X) > sample_size:
        idx = np.random.RandomState(42).choice(len(X), sample_size, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X
    inertias, sil_scores = [], []
    K_range = range(2, max_k + 1)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=3, max_iter=100)
        labels = km.fit_predict(X_sample)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_sample, labels, sample_size=min(5000, len(X_sample))))
    best_k = list(K_range)[np.argmax(sil_scores)]
    return list(K_range), inertias, sil_scores, best_k

def evaluate(X, labels, name):
    if len(set(labels)) < 2:
        return {'name': name, 'silhouette': None, 'davies_bouldin': None,
                'calinski_harabasz': None, 'n_clusters': len(set(labels)) - (1 if -1 in labels else 0)}
    mask = labels != -1
    if mask.sum() < 2:
        return {'name': name, 'silhouette': None, 'davies_bouldin': None,
                'calinski_harabasz': None, 'n_clusters': 0}
    X_m, y_m = X[mask], labels[mask]
    sample_size = min(20000, len(X_m))
    idx = np.random.RandomState(42).choice(len(X_m), sample_size, replace=False)
    X_s, y_s = X_m[idx], y_m[idx]
    return {
        'name': name,
        'silhouette': round(float(silhouette_score(X_s, y_s)), 4),
        'davies_bouldin': round(float(davies_bouldin_score(X_s, y_s)), 4),
        'calinski_harabasz': round(float(calinski_harabasz_score(X_s, y_s)), 4),
        'n_clusters': len(set(labels[mask]))
    }

def plot_elbow(K_range, inertias, sil_scores, best_k):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(K_range, inertias, 'bo-')
    axes[0].set_xlabel('K')
    axes[0].set_ylabel('Inertia')
    axes[0].set_title('Elbow Method')
    axes[0].axvline(x=best_k, color='r', linestyle='--', label=f'Best K={best_k}')
    axes[0].legend()
    axes[1].plot(K_range, sil_scores, 'ro-')
    axes[1].set_xlabel('K')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Score')
    axes[1].axvline(x=best_k, color='r', linestyle='--', label=f'Best K={best_k}')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/elbow_silhouette.png", dpi=150, bbox_inches='tight')
    plt.close()

def plot_operational_clusters(df):
    colors = [OPERATIONAL_CLUSTERS[c]['color'] for c in df['OpCluster'].unique()]
    fig = px.histogram(df, x='OpCluster', color='OpCluster',
                       title='Распределение ячеек по операционным кластерам',
                       labels={'OpCluster': 'Кластер', 'count': 'Количество'},
                       color_discrete_sequence=colors)
    fig.write_html(f"{OUTPUT_DIR}/operational_distribution.html")

    sample_idx = np.random.RandomState(42).choice(len(df), min(5000, len(df)), replace=False)
    df_s = df.iloc[sample_idx][['AvailPhysical', 'Volume', 'OpCluster']].copy()
    df_s['OpCluster'] = df_s['OpCluster'].map(lambda x: OPERATIONAL_CLUSTERS[x]['name'])
    fig = px.scatter(df_s, x='AvailPhysical', y='Volume', color='OpCluster',
                     title='Операционные кластеры (2D)', opacity=0.6)
    fig.write_html(f"{OUTPUT_DIR}/operational_2d.html")

def plot_ml_clusters(labels):
    unique, counts = np.unique(labels, return_counts=True)
    fig = px.bar(x=unique.astype(str), y=counts, title='ML-кластеры (KMeans)',
                 labels={'x': 'Cluster', 'y': 'Count'})
    fig.write_html(f"{OUTPUT_DIR}/ml_cluster_distribution.html")

def plot_feature_heatmap(df, labels, feature_cols):
    df_plot = df[feature_cols[:8]].copy()
    df_plot['Cluster'] = labels
    cluster_means = df_plot.groupby('Cluster').mean()
    fig = px.imshow(cluster_means, title='Средние значения признаков по ML-кластерам',
                    labels=dict(x="Признак", y="Кластер", color="Значение"))
    fig.write_html(f"{OUTPUT_DIR}/feature_heatmap.html")

def generate_recommendations(df):
    recommendations = {}
    for c in sorted(df['OpCluster'].unique()):
        mask = df['OpCluster'] == c
        cluster_data = df[mask]
        info = OPERATIONAL_CLUSTERS[c]
        rec = {
            'cluster_id': int(c),
            'name': info['name'],
            'role': info['role'],
            'rules': info['rules'],
            'count': int(mask.sum()),
            'pct': round(float(mask.sum() / len(df) * 100), 1),
            'avg_volume': round(float(cluster_data['Volume'].mean()), 2),
            'avg_fill_ratio': round(float(cluster_data['fill_ratio'].mean()), 2),
            'blocked_pct': round(float(cluster_data['is_blocked'].mean() * 100), 1),
            'quarantine_pct': round(float(cluster_data['is_quarantine'].mean() * 100), 1),
            'top_stores': {str(k): int(v) for k, v in cluster_data['InventLocationId'].value_counts().head(3).items()},
        }
        if c == 0:
            rec['action'] = 'Размещать AX/BX хиты, монозоны, быстрый replenishment'
        elif c == 1:
            rec['action'] = 'FEFO как hard rule, строгий учет партий/сроков'
        elif c == 2:
            rec['action'] = 'must-link для family/group, соседние ячейки'
        elif c == 3:
            rec['action'] = 'BY/CY стабильные, баланс доступности и емкости'
        elif c == 4:
            rec['action'] = 'CZ, редкие новинки, пополнение по потребности'
        elif c == 5:
            rec['action'] = 'cannot-link с общими зонами, раздельный учет'
        recommendations[f'Cluster_{c}'] = rec
    return recommendations

def generate_wms_export(df):
    """Экспорт для WMS: cell_id, cluster, confidence, manual_review_flag."""
    export = df[['WMSLocationId', 'InventLocationId', 'OpCluster',
                 'is_blocked', 'is_quarantine', 'fill_ratio']].copy()
    export.columns = ['cell_id', 'warehouse', 'recommended_cluster',
                      'blocked', 'quarantine', 'fill_ratio']

    export['cluster_name'] = export['recommended_cluster'].map(
        lambda x: OPERATIONAL_CLUSTERS[x]['name']
    )
    export['manual_review_flag'] = (
        (export['blocked'] == 1) |
        (export['quarantine'] == 1) |
        (export['fill_ratio'] > 0.95)
    ).astype(int)

    export['confidence'] = np.where(
        export['manual_review_flag'] == 1, 0.5, 0.85
    )

    return export

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 70)
    print("КЛАСТЕРИЗАЦИЯ СКЛАДСКИХ ЯЧЕЕК WMS")
    print("Двухуровневая схема: ML-кластеры + операционные правила")
    print("=" * 70)

    t_start = time.time()

    print("\n[1/8] Загрузка данных...")
    df = load_data(DATA_PATH)
    print(f"  Строк: {len(df):,}, колонок: {len(df.columns)}")

    print("\n[2/8] EDA...")
    eda_report = eda(df)
    with open(f"{OUTPUT_DIR}/eda_report.json", 'w', encoding='utf-8') as f:
        json.dump(eda_report, f, ensure_ascii=False, indent=2, default=str)
    print(f"  Пропусков: {sum(eda_report['nulls'].values()):,}")

    print("\n[3/8] Hard constraints (блокировка, безопасность, FEFO)...")
    df = apply_hard_constraints(df)
    print(f"  Заблокировано: {df['is_blocked'].sum():,} ({df['is_blocked'].mean()*100:.1f}%)")
    print(f"  Карантин/безопасность: {df['is_quarantine'].sum():,} ({df['is_quarantine'].mean()*100:.1f}%)")
    print(f"  Пустые ячейки: {df['is_empty'].sum():,} ({df['is_empty'].mean()*100:.1f}%)")

    print("\n[4/8] Назначение операционных кластеров (правила)...")
    df['OpCluster'] = df.apply(assign_operational_cluster, axis=1)
    for c in sorted(df['OpCluster'].unique()):
        n = (df['OpCluster'] == c).sum()
        name = OPERATIONAL_CLUSTERS[c]['name']
        print(f"  {name}: {n:,} ячеек ({n/len(df)*100:.1f}%)")
    plot_operational_clusters(df)

    print("\n[5/8] Построение матрицы признаков...")
    X, df_proc, scaler, le_dict, feature_cols = build_feature_matrix(df)
    print(f"  Признаков: {len(feature_cols)}, матрица: {X.shape}")

    print("\n[6/8] Поиск K (ML)...")
    K_range, inertias, sil_scores, best_k = find_optimal_k(X.values)
    print(f"  Best K: {best_k} (silhouette={max(sil_scores):.4f})")
    plot_elbow(K_range, inertias, sil_scores, best_k)

    print("\n[7/8] K-Means...")
    t0 = time.time()
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=5, max_iter=300)
    labels_km = kmeans.fit_predict(X.values)
    metrics_km = evaluate(X.values, labels_km, 'K-Means')
    print(f"  Время: {time.time()-t0:.1f}s")
    print(f"  Silhouette: {metrics_km['silhouette']}, DB: {metrics_km['davies_bouldin']}, CH: {metrics_km['calinski_harabasz']}")
    plot_ml_clusters(labels_km)
    plot_feature_heatmap(df_proc, labels_km, feature_cols)

    print("\n[8/8] Сохранение...")
    df_proc['Cluster_KMeans'] = labels_km
    df_proc['OpCluster'] = df['OpCluster']
    df_proc['is_blocked'] = df['is_blocked']
    df_proc['is_quarantine'] = df['is_quarantine']
    df_proc['fill_ratio'] = df['fill_ratio']
    df_proc.to_csv(f"{OUTPUT_DIR}/clustered_cells.csv", index=False, sep=';')

    wms_export = generate_wms_export(df)
    wms_export.to_csv(f"{OUTPUT_DIR}/wms_export.csv", index=False, sep=';')
    print(f"  WMS экспорт: {OUTPUT_DIR}/wms_export.csv")

    joblib.dump(kmeans, f"{MODEL_DIR}/kmeans_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(le_dict, f"{MODEL_DIR}/label_encoders.pkl")

    recommendations = generate_recommendations(df)
    with open(f"{OUTPUT_DIR}/recommendations.json", 'w', encoding='utf-8') as f:
        json.dump(recommendations, f, ensure_ascii=False, indent=2)
    with open(f"{OUTPUT_DIR}/metrics.json", 'w', encoding='utf-8') as f:
        json.dump({'kmeans': metrics_km}, f, indent=2)

    print("\n" + "=" * 70)
    print("ОПЕРАЦИОННЫЕ КЛАСТЕРЫ:")
    print("-" * 70)
    for c in sorted(OPERATIONAL_CLUSTERS.keys()):
        info = OPERATIONAL_CLUSTERS[c]
        n = (df['OpCluster'] == c).sum()
        print(f"  {c}: {info['name']}")
        print(f"     Роль: {info['role']}")
        print(f"     Ячеек: {n:,} ({n/len(df)*100:.1f}%)")
        print(f"     Правила: {info['rules']}")
    print("-" * 70)
    print(f"ML метрики: Silhouette={metrics_km['silhouette']}, DB={metrics_km['davies_bouldin']}")
    elapsed = time.time() - t_start
    print(f"\nГОТОВО! ({elapsed:.0f}s)")
    print(f"  Модели: {MODEL_DIR}/")
    print(f"  Результаты: {OUTPUT_DIR}/")
    print(f"  WMS экспорт: {OUTPUT_DIR}/wms_export.csv")
    print("=" * 70)

if __name__ == '__main__':
    main()
