import pandas as pd
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(BASE_DIR, "Export")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

OPERATIONAL_CLUSTERS = {
    0: 'Горячий фронт',
    2: 'Семейный кластер',
    3: 'Среднеоборачиваемый буфер',
    4: 'Холодный резерв',
    5: 'Безопасность и карантин',
}

def load_table(filename, encoding='cp1251'):
    path = os.path.join(EXPORT_DIR, filename)
    if not os.path.exists(path):
        print(f"  WARNING: {filename} not found")
        return pd.DataFrame()
    df = pd.read_csv(path, sep=';', encoding=encoding, low_memory=False)
    return df

def load_all_data():
    print("Loading WMSLocation...")
    wl = load_table('WMSLocation.csv')
    print(f"  {len(wl):,} rows, columns: {list(wl.columns[:10])}...")

    print("Loading WMSStoreArea...")
    sa = load_table('WMSStoreArea.csv')
    print(f"  {len(sa):,} rows")

    print("Loading InventLocation...")
    il = load_table('InventLocation.csv')
    print(f"  {len(il):,} rows")

    print("Loading InventSum (columns: INVENTDIMID, AVAILPHYSICAL, PHYSICALINVENT, RESERVPHYSICAL, RESERVORDERED, ITEMID)...")
    inv_sum_path = os.path.join(EXPORT_DIR, 'InventSum.csv')
    usecols_inv = ['INVENTDIMID', 'AVAILPHYSICAL', 'PHYSICALINVENT', 'RESERVPHYSICAL', 'RESERVORDERED', 'ITEMID']
    inv_sum = pd.read_csv(inv_sum_path, sep=';', encoding='utf-8-sig',
                          usecols=usecols_inv, low_memory=False)
    print(f"  {len(inv_sum):,} rows")

    print("Loading InventBatch (skip - not needed for clustering)...")
    ib = pd.DataFrame()

    print("Loading InventDim parts (columns: INVENTDIMID, WMSLOCATIONID)...")
    dim_parts = []
    usecols = ['INVENTDIMID', 'WMSLOCATIONID']
    for i in range(1, 14):
        f = f'InventDim_part{i}.csv'
        path = os.path.join(EXPORT_DIR, f)
        if os.path.exists(path):
            try:
                part = pd.read_csv(path, sep=';', encoding='cp1251',
                                   usecols=usecols, low_memory=False)
                dim_parts.append(part)
                print(f"  {f}: {len(part):,} rows")
            except Exception as e:
                print(f"  Error loading {f}: {e}")
    id_df = pd.concat(dim_parts, ignore_index=True) if dim_parts else pd.DataFrame()
    print(f"  Total: {len(id_df):,} rows")

    return wl, sa, il, inv_sum, ib, id_df

def build_dataset(wl, sa, il, inv_sum, ib, id_df):
    print("\nBuilding dataset...")

    wl_cols = {
        'WMSLOCATIONID': 'WMSLocationId',
        'INVENTLOCATIONID': 'InventLocationId',
        'LOCATIONTYPE': 'LocationType',
        'STOREAREAID': 'StoreAreaId',
        'VOLUME': 'Volume',
        'HEIGHT': 'Height',
        'INPUTBLOCKINGCAUSEID': 'InputBlockingCauseId',
        'OUTPUTBLOCKINGCAUSEID': 'OutputBlockingCauseId',
        'ZONEID': 'ZONEID',
        'MAXVOLUME': 'MaxVolume',
        'MAXWEIGHT': 'MaxWeight',
    }
    df = wl[[c for c in wl_cols if c in wl.columns]].rename(columns=wl_cols)

    for col in ['InputBlockingCauseId', 'OutputBlockingCauseId']:
        df[col] = df[col].fillna('')

    df['IsBlocked'] = ((df['InputBlockingCauseId'] != '') | (df['OutputBlockingCauseId'] != '')).astype(int)

    for col in ['Volume', 'Height', 'MaxVolume', 'MaxWeight']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    if len(id_df) > 0 and len(inv_sum) > 0:
        dim_cols = {}
        for c in id_df.columns:
            if c.upper() == 'INVENTDIMID':
                dim_cols[c] = 'InventDimId'
            elif c.upper() == 'WMSLOCATIONID':
                dim_cols[c] = 'WMSLocationId_dim'
        id_df = id_df.rename(columns=dim_cols)

        inv_cols = {}
        for c in inv_sum.columns:
            if c.upper() == 'INVENTDIMID':
                inv_cols[c] = 'InventDimId'
            elif c.upper() == 'AVAILPHYSICAL':
                inv_cols[c] = 'AvailPhysical'
            elif c.upper() == 'PHYSICALINVENT':
                inv_cols[c] = 'PhysicalInvent'
            elif c.upper() == 'RESERVPHYSICAL':
                inv_cols[c] = 'ReservPhysical'
            elif c.upper() == 'RESERVORDERED':
                inv_cols[c] = 'ReservOrdered'
            elif c.upper() == 'ITEMID':
                inv_cols[c] = 'ItemId'
        inv_sum = inv_sum.rename(columns=inv_cols)

        if 'WMSLocationId_dim' in id_df.columns:
            dim_loc = id_df[id_df['WMSLocationId_dim'].notna()][['InventDimId', 'WMSLocationId_dim']].copy()
        elif 'WMSLOCATIONID' in id_df.columns:
            id_df = id_df.rename(columns={'WMSLOCATIONID': 'WMSLocationId_dim'})
            dim_loc = id_df[id_df['WMSLocationId_dim'].notna()][['InventDimId', 'WMSLocationId_dim']].copy()
        else:
            dim_loc = pd.DataFrame()

        if len(dim_loc) > 0 and 'InventDimId' in inv_sum.columns:
            inv_merged = inv_sum.merge(dim_loc, on='InventDimId', how='inner')
            num_cols = ['AvailPhysical', 'PhysicalInvent', 'ReservPhysical', 'ReservOrdered']
            for c in num_cols:
                if c in inv_merged.columns:
                    inv_merged[c] = pd.to_numeric(inv_merged[c], errors='coerce').fillna(0)

            inv_agg = inv_merged.groupby('WMSLocationId_dim').agg({
                c: 'sum' for c in num_cols if c in inv_merged.columns
            }).reset_index()
            inv_agg = inv_agg.rename(columns={'WMSLocationId_dim': 'WMSLocationId'})
            df = df.merge(inv_agg, on='WMSLocationId', how='left')
            print(f"  Merged inventory: {len(inv_agg):,} locations with data")

    for col in ['AvailPhysical', 'PhysicalInvent', 'ReservPhysical', 'ReservOrdered']:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0)

    print(f"  Final dataset: {len(df):,} rows, {len(df.columns)} columns")
    return df

def apply_constraints_and_classify(df):
    print("\nApplying hard constraints...")

    df['is_blocked'] = ((df['InputBlockingCauseId'] != '') |
                        (df['OutputBlockingCauseId'] != '') |
                        (df['IsBlocked'] == 1)).astype(int)

    blocking = df['InputBlockingCauseId'].fillna('') + ' ' + df['OutputBlockingCauseId'].fillna('')
    df['is_safety_blocked'] = blocking.str.contains(
        'Спецячейка|Недоступно|недоступно|спецячейка', case=False, na=False
    ).astype(int)

    df['is_quarantine'] = (df['StoreAreaId'].fillna('').str.contains(
        'ОХР_Спец|недоступно', case=False, na=False
    ) | df['is_safety_blocked']).astype(int)

    df['fill_ratio'] = np.where(
        df['Volume'] > 0,
        df['AvailPhysical'].clip(lower=0) / df['Volume'].clip(lower=0.001),
        0
    ).clip(0, 1)

    df['has_reserv'] = (df['ReservPhysical'] > 0).astype(int)
    df['reserv_ratio'] = np.where(
        df['PhysicalInvent'] > 0,
        df['ReservPhysical'] / df['PhysicalInvent'].clip(lower=0.001),
        0
    ).clip(0, 1)

    df['is_empty'] = (df['AvailPhysical'] <= 0).astype(int)
    df['is_overfilled'] = (df['fill_ratio'] > 0.9).astype(int)

    print(f"  Blocked: {df['is_blocked'].sum():,} ({df['is_blocked'].mean()*100:.1f}%)")
    print(f"  Safety blocked: {df['is_safety_blocked'].sum():,}")
    print(f"  Quarantine: {df['is_quarantine'].sum():,} ({df['is_quarantine'].mean()*100:.1f}%)")
    print(f"  Empty: {df['is_empty'].sum():,} ({df['is_empty'].mean()*100:.1f}%)")

    print("\nAssigning operational clusters...")
    def assign_cluster(row):
        if row['is_quarantine'] == 1 or row['is_safety_blocked'] == 1:
            return 5
        if row['is_blocked'] == 1:
            return 4
        if row['is_empty'] == 1:
            return 4
        if row['fill_ratio'] > 0.7 and row['has_reserv'] == 1:
            return 0
        if row['fill_ratio'] > 0.5 and row['reserv_ratio'] > 0.3:
            return 3
        loc_type = row.get('LocationType', 0)
        if row['fill_ratio'] > 0.3 and loc_type in [1, 2]:
            return 2
        if row['fill_ratio'] > 0.1:
            return 3
        return 4

    df['OpCluster'] = df.apply(assign_cluster, axis=1)
    df['OpClusterName'] = df['OpCluster'].map(OPERATIONAL_CLUSTERS)

    for c in sorted(df['OpCluster'].unique()):
        n = (df['OpCluster'] == c).sum()
        name = OPERATIONAL_CLUSTERS.get(c, f'Unknown {c}')
        print(f"  {name}: {n:,} ({n/len(df)*100:.1f}%)")

    return df

def predict_ml(df, scaler, le_dict, kmeans):
    print("\nML prediction...")
    df_p = df.copy()

    cat_cols = list(le_dict.keys())
    for col in cat_cols:
        if col in df_p.columns:
            le = le_dict[col]
            df_p[col] = df_p[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df_p[col + '_enc'] = le.transform(df_p[col])

    num_cols = ['Volume', 'Height', 'AvailPhysical', 'PhysicalInvent',
                'ReservPhysical', 'ReservOrdered', 'fill_ratio', 'reserv_ratio']
    available_num = [c for c in num_cols if c in df_p.columns]
    for col in available_num:
        df_p[col] = pd.to_numeric(df_p[col], errors='coerce').fillna(0)

    df_p[available_num] = scaler.transform(df_p[available_num])

    feature_cols = available_num + [c + '_enc' for c in cat_cols if c in df_p.columns]
    feature_cols += ['is_blocked', 'is_safety_blocked', 'is_quarantine',
                     'has_reserv', 'is_empty', 'is_overfilled']
    for col in feature_cols:
        if col not in df_p.columns:
            df_p[col] = 0

    X = df_p[feature_cols].fillna(0).values
    labels = kmeans.predict(X)
    df_p['Cluster_KMeans'] = labels

    for c in sorted(set(labels)):
        n = (labels == c).sum()
        print(f"  ML Cluster {c}: {n:,}")

    return df_p

def export_wms(df):
    export = df[['WMSLocationId', 'InventLocationId', 'OpCluster', 'OpClusterName',
                 'Cluster_KMeans', 'is_blocked', 'is_quarantine', 'fill_ratio',
                 'AvailPhysical', 'Volume']].copy()
    export.columns = ['cell_id', 'warehouse', 'recommended_cluster', 'cluster_name',
                      'ml_cluster', 'blocked', 'quarantine', 'fill_ratio',
                      'available_physical', 'volume']
    export['manual_review_flag'] = ((export['blocked'] == 1) | (export['quarantine'] == 1)).astype(int)
    export['confidence'] = np.where(export['manual_review_flag'] == 1, 0.5, 0.85)
    return export

def main():
    print("=" * 70)
    print("ТЕСТ НА РЕАЛЬНЫХ ДАННЫХ ИЗ EXPORT")
    print("=" * 70)

    wl, sa, il, inv_sum, ib, id_df = load_all_data()

    if len(wl) == 0:
        print("ERROR: WMSLocation.csv not found!")
        return

    df = build_dataset(wl, sa, il, inv_sum, ib, id_df)

    df = apply_constraints_and_classify(df)

    print("\nLoading ML model...")
    kmeans = joblib.load(os.path.join(BASE_DIR, "models", "kmeans_model.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
    le_dict = joblib.load(os.path.join(BASE_DIR, "models", "label_encoders.pkl"))

    df = predict_ml(df, scaler, le_dict, kmeans)

    export = export_wms(df)
    export_path = os.path.join(OUTPUT_DIR, "wms_export_real.csv")
    export.to_csv(export_path, index=False, sep=';', encoding='utf-8-sig')
    print(f"\nWMS export saved: {export_path}")

    df.to_csv(os.path.join(OUTPUT_DIR, "clustered_cells_real.csv"), index=False, sep=';', encoding='utf-8-sig')

    print("\n" + "=" * 70)
    print("ИТОГИ НА РЕАЛЬНЫХ ДАННЫХ:")
    print("-" * 70)
    print(f"  Всего ячеек: {len(df):,}")
    print(f"  Заблокировано: {df['is_blocked'].sum():,}")
    print(f"  Карантин: {df['is_quarantine'].sum():,}")
    print(f"\n  Операционные кластеры:")
    for c in sorted(df['OpCluster'].unique()):
        n = (df['OpCluster'] == c).sum()
        name = OPERATIONAL_CLUSTERS.get(c, f'Unknown {c}')
        print(f"    {name}: {n:,} ({n/len(df)*100:.1f}%)")
    print(f"\n  ML кластеры:")
    for c in sorted(df['Cluster_KMeans'].unique()):
        n = (df['Cluster_KMeans'] == c).sum()
        print(f"    Cluster {c}: {n:,}")
    print(f"\n  Manual review: {export['manual_review_flag'].sum():,}")
    print("=" * 70)

if __name__ == '__main__':
    main()
