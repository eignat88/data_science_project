import pandas as pd
import numpy as np
import os
import time
import chardet
from pathlib import Path

BASE_DIR = Path(__file__).parent
EXPORT_DIR = BASE_DIR / "Export"
DATA_DIR = BASE_DIR / "data"

def detect_encoding(file_path, sample_size=10000):
    with open(file_path, 'rb') as f:
        raw = f.read(sample_size)
    result = chardet.detect(raw)
    return result['encoding']

def load_csv_smart(file_path, chunksize=None, encoding='utf-8'):
    file_size = os.path.getsize(file_path) / (1024 * 1024)
    print(f"  Загрузка {os.path.basename(file_path)} ({file_size:.1f} MB)...")
    
    if file_size > 500 and chunksize is None:
        chunksize = 100000
        chunks = []
        for chunk in pd.read_csv(file_path, sep=';', encoding=encoding, 
                                  low_memory=False, chunksize=chunksize):
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.read_csv(file_path, sep=';', encoding=encoding, low_memory=False)
    
    return df

def load_small_tables():
    print("\n[1/4] Загрузка справочников...")
    
    wms_location = load_csv_smart(EXPORT_DIR / "WMSLocation.csv")
    print(f"  WMSLocation: {len(wms_location):,} строк")
    
    wms_store_area = load_csv_smart(EXPORT_DIR / "WMSStoreArea.csv")
    print(f"  WMSStoreArea: {len(wms_store_area):,} строк")
    
    invent_location = load_csv_smart(EXPORT_DIR / "InventLocation.csv")
    print(f"  InventLocation: {len(invent_location):,} строк")
    
    return wms_location, wms_store_area, invent_location

def load_invent_dim():
    print("\n[2/4] Загрузка InventDim (10 частей)...")
    
    parts = []
    for i in range(1, 11):
        file_path = EXPORT_DIR / f"InventDim_part{i}.csv"
        if file_path.exists():
            df = load_csv_smart(file_path)
            parts.append(df)
            print(f"  Part {i}: {len(df):,} строк")
    
    invent_dim = pd.concat(parts, ignore_index=True)
    invent_dim = invent_dim.drop_duplicates(subset=['INVENTDIMID'])
    print(f"  Итого InventDim: {len(invent_dim):,} строк (уникальных)")
    
    return invent_dim

def load_invent_sum():
    print("\n[3/4] Загрузка InventSum...")
    
    invent_sum = load_csv_smart(EXPORT_DIR / "InventSum.csv")
    print(f"  InventSum: {len(invent_sum):,} строк")
    
    return invent_sum

def load_invent_batch():
    print("\n[4/4] Загрузка InventBatch...")
    
    invent_batch = load_csv_smart(EXPORT_DIR / "InventBatch.csv")
    print(f"  InventBatch: {len(invent_batch):,} строк")
    
    return invent_batch

def merge_data(wms_location, wms_store_area, invent_location, 
               invent_dim, invent_sum, invent_batch):
    print("\n[5/6] Объединение данных...")
    
    df = wms_location.copy()
    
    df = df.merge(
        invent_location[['INVENTLOCATIONID', 'ALK_ECON']],
        on='INVENTLOCATIONID',
        how='left',
        suffixes=('', '_loc')
    )
    
    df = df.merge(
        wms_store_area[['STOREAREAID', 'ALK_ECMIXING']],
        on='STOREAREAID',
        how='left',
        suffixes=('', '_area')
    )
    
    invent_sum_agg = invent_sum.groupby('INVENTDIMID').agg({
        'AVAILPHYSICAL': 'sum',
        'PHYSICALINVENT': 'sum',
        'RESERVPHYSICAL': 'sum',
        'RESERVORDERED': 'sum'
    }).reset_index()
    
    df = df.merge(
        invent_dim[['INVENTDIMID', 'WMSLOCATIONID', 'INVENTBATCHID']],
        left_on='WMSLOCATIONID',
        right_on='WMSLOCATIONID',
        how='left',
        suffixes=('', '_dim')
    )
    
    df = df.merge(
        invent_sum_agg,
        on='INVENTDIMID',
        how='left'
    )
    
    df = df.merge(
        invent_batch[['INVENTBATCHID', 'ALK_ECMARKCODEAPPLIED']],
        on='INVENTBATCHID',
        how='left',
        suffixes=('', '_batch')
    )
    
    for col in ['AVAILPHYSICAL', 'PHYSICALINVENT', 'RESERVPHYSICAL', 'RESERVORDERED']:
        df[col] = df[col].fillna(0)
    
    df['ISBLOCKED'] = (
        (df['INPUTBLOCKINGCAUSEID'].fillna('') != '') | 
        (df['OUTPUTBLOCKINGCAUSEID'].fillna('') != '')
    ).astype(int)
    
    print(f"  Объединённый датасет: {len(df):,} строк, {len(df.columns)} колонок")
    
    return df

def save_parquet(df, name='cells_data'):
    DATA_DIR.mkdir(exist_ok=True)
    
    output_path = DATA_DIR / f"{name}.parquet"
    df.to_parquet(output_path, index=False)
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Сохранено: {output_path} ({file_size:.1f} MB)")
    
    return output_path

def main():
    print("=" * 60)
    print("ЗАГРУЗКА И ОБЪЕДИНЕНИЕ ДАННЫХ ИЗ EXPORT")
    print("=" * 60)
    
    t_start = time.time()
    
    wms_location, wms_store_area, invent_location = load_small_tables()
    invent_dim = load_invent_dim()
    invent_sum = load_invent_sum()
    invent_batch = load_invent_batch()
    
    df = merge_data(
        wms_location, wms_store_area, invent_location,
        invent_dim, invent_sum, invent_batch
    )
    
    output_path = save_parquet(df)
    
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"ГОТОВО! ({elapsed:.0f}s)")
    print(f"  Файл: {output_path}")
    print(f"  Строк: {len(df):,}")
    print(f"  Колонок: {len(df.columns)}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
