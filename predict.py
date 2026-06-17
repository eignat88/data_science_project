import pandas as pd
import numpy as np
import joblib
import argparse
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

OPERATIONAL_CLUSTERS = {
    0: 'Горячий фронт',
    2: 'Семейный кластер',
    3: 'Среднеоборачиваемый буфер',
    4: 'Холодный резерв',
    5: 'Безопасность и карантин',
}

def load_artifacts():
    kmeans = joblib.load(f"{MODEL_DIR}/kmeans_model.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    le_dict = joblib.load(f"{MODEL_DIR}/label_encoders.pkl")
    return kmeans, scaler, le_dict

def apply_hard_constraints(df):
    df_c = df.copy()

    for col in ['InputBlockingCauseId', 'OutputBlockingCauseId']:
        if col in df_c.columns:
            df_c[col] = df_c[col].fillna('')

    if 'IsBlocked' not in df_c.columns:
        df_c['IsBlocked'] = 0

    df_c['is_blocked'] = ((df_c.get('InputBlockingCauseId', pd.Series(['']*len(df_c))) != '') |
                          (df_c.get('OutputBlockingCauseId', pd.Series(['']*len(df_c))) != '') |
                          (df_c['IsBlocked'] == 1)).astype(int)

    blocking = df_c.get('InputBlockingCauseId', pd.Series(['']*len(df_c))).fillna('') + ' ' + \
               df_c.get('OutputBlockingCauseId', pd.Series(['']*len(df_c))).fillna('')
    df_c['is_safety_blocked'] = blocking.str.contains(
        'Спецячейка|Недоступно|недоступно', case=False, na=False
    ).astype(int)

    df_c['is_quarantine'] = (df_c.get('StoreAreaId', pd.Series(['']*len(df_c))).fillna('').str.contains(
        'ОХР_Спец|недоступно', case=False, na=False
    ) | df_c['is_safety_blocked']).astype(int)

    for col in ['Volume', 'AvailPhysical', 'PhysicalInvent', 'ReservPhysical']:
        if col in df_c.columns:
            df_c[col] = pd.to_numeric(df_c[col], errors='coerce').fillna(0)

    df_c['fill_ratio'] = np.where(
        df_c['Volume'] > 0,
        df_c['AvailPhysical'].clip(lower=0) / df_c['Volume'].clip(lower=0.001),
        0
    )
    df_c['fill_ratio'] = df_c['fill_ratio'].clip(0, 1)

    df_c['has_reserv'] = (df_c.get('ReservPhysical', 0) > 0).astype(int)
    df_c['reserv_ratio'] = np.where(
        df_c['PhysicalInvent'] > 0,
        df_c.get('ReservPhysical', 0) / df_c['PhysicalInvent'].clip(lower=0.001),
        0
    )
    df_c['reserv_ratio'] = df_c['reserv_ratio'].clip(0, 1)

    df_c['is_empty'] = (df_c['AvailPhysical'] <= 0).astype(int)

    return df_c

def assign_operational_cluster(row):
    if row['is_quarantine'] == 1:
        return 5
    if row['is_safety_blocked'] == 1:
        return 5
    if row['is_blocked'] == 1:
        return 4
    if row['is_empty'] == 1:
        return 4

    loc_type = row.get('LocationType', 0)

    if row['fill_ratio'] > 0.7 and row['has_reserv'] == 1:
        return 0
    if row['fill_ratio'] > 0.5 and row['reserv_ratio'] > 0.3:
        return 3
    if row['fill_ratio'] > 0.3 and loc_type in [1, 2]:
        return 2
    if row['fill_ratio'] > 0.1:
        return 3
    return 4

def preprocess_new(df, scaler, le_dict):
    df_clean = df.copy()
    for col in ['InputBlockingCauseId', 'OutputBlockingCauseId']:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna('')

    for col in ['Volume', 'Height', 'AvailPhysical', 'PhysicalInvent', 'ReservPhysical', 'ReservOrdered']:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)

    df_clean['fill_ratio'] = np.where(
        df_clean.get('Volume', 0) > 0,
        df_clean.get('AvailPhysical', 0).clip(lower=0) / df_clean['Volume'].clip(lower=0.001),
        0
    ).clip(0, 1)
    df_clean['reserv_ratio'] = np.where(
        df_clean.get('PhysicalInvent', 0) > 0,
        df_clean.get('ReservPhysical', 0) / df_clean['PhysicalInvent'].clip(lower=0.001),
        0
    ).clip(0, 1)
    df_clean['has_reserv'] = (df_clean.get('ReservPhysical', 0) > 0).astype(int)
    df_clean['is_empty'] = (df_clean.get('AvailPhysical', 0) <= 0).astype(int)
    df_clean['is_overfilled'] = (df_clean['fill_ratio'] > 0.9).astype(int)

    num_cols = ['Volume', 'Height', 'AvailPhysical', 'PhysicalInvent', 'ReservPhysical', 'ReservOrdered',
                'fill_ratio', 'reserv_ratio']
    available_num = [c for c in num_cols if c in df_clean.columns]
    df_clean[available_num] = scaler.transform(df_clean[available_num])

    cat_cols = list(le_dict.keys())
    for col in cat_cols:
        if col in df_clean.columns:
            le = le_dict[col]
            df_clean[col] = df_clean[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df_clean[col + '_enc'] = le.transform(df_clean[col])

    feature_cols = available_num + [c + '_enc' for c in cat_cols if c in df_clean.columns]
    feature_cols += ['is_blocked', 'is_safety_blocked', 'is_quarantine',
                     'has_reserv', 'is_empty', 'is_overfilled']
    for col in feature_cols:
        if col not in df_clean.columns:
            df_clean[col] = 0
    X = df_clean[feature_cols].fillna(0)
    return X, df_clean

def predict(input_path, output_path):
    kmeans, scaler, le_dict = load_artifacts()
    df = pd.read_csv(input_path, sep=';', encoding='utf-8-sig', low_memory=False)

    df = apply_hard_constraints(df)

    X, df_processed = preprocess_new(df, scaler, le_dict)
    labels = kmeans.predict(X)
    df_processed['Cluster_KMeans'] = labels

    df_processed['OpCluster'] = df_processed.apply(assign_operational_cluster, axis=1)
    df_processed['OpClusterName'] = df_processed['OpCluster'].map(OPERATIONAL_CLUSTERS)

    export = df_processed[['WMSLocationId', 'InventLocationId', 'OpCluster', 'OpClusterName',
                           'Cluster_KMeans', 'is_blocked', 'is_quarantine', 'fill_ratio']].copy()
    export.columns = ['cell_id', 'warehouse', 'recommended_cluster', 'cluster_name',
                      'ml_cluster', 'blocked', 'quarantine', 'fill_ratio']
    export['manual_review_flag'] = ((export['blocked'] == 1) | (export['quarantine'] == 1)).astype(int)
    export['confidence'] = np.where(export['manual_review_flag'] == 1, 0.5, 0.85)
    export.to_csv(output_path, index=False, sep=';', encoding='utf-8-sig')

    print(f"Predictions saved: {output_path}")
    print(f"\nOperational clusters:")
    for c in sorted(export['recommended_cluster'].unique()):
        n = (export['recommended_cluster'] == c).sum()
        name = export[export['recommended_cluster'] == c]['cluster_name'].iloc[0]
        print(f"  {c}: {name} - {n:,} cells")
    print(f"\nManual review: {export['manual_review_flag'].sum():,} cells")
    return df_processed

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', help='Input CSV path')
    parser.add_argument('--output', default='predictions.csv', help='Output CSV path')
    args = parser.parse_args()
    predict(args.input, args.output)
