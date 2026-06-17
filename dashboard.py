import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Кластеризация ячеек WMS", layout="wide")

OPERATIONAL_CLUSTERS = {
    0: {'name': 'Горячий фронт', 'color': '#e74c3c'},
    2: {'name': 'Семейный кластер', 'color': '#f39c12'},
    3: {'name': 'Среднеоборачиваемый буфер', 'color': '#3498db'},
    4: {'name': 'Холодный резерв', 'color': '#9b59b6'},
    5: {'name': 'Безопасность и карантин', 'color': '#95a5a6'},
}

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "outputs/clustered_cells.csv"), sep=';', encoding='utf-8-sig')
    return df

@st.cache_data
def load_wms_export():
    path = os.path.join(BASE_DIR, "outputs/wms_export.csv")
    if os.path.exists(path):
        return pd.read_csv(path, sep=';', encoding='utf-8-sig')
    return None

@st.cache_data
def load_recommendations():
    with open(os.path.join(BASE_DIR, "outputs/recommendations.json"), 'r', encoding='utf-8') as f:
        return json.load(f)

@st.cache_data
def load_metrics():
    with open(os.path.join(BASE_DIR, "outputs/metrics.json"), 'r', encoding='utf-8') as f:
        return json.load(f)

st.title("Кластеризация складских ячеек WMS")
st.markdown("Двухуровневая схема: ML-кластеры + операционные правила")

df = load_data()
wms = load_wms_export()
recommendations = load_recommendations()
metrics = load_metrics()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Обзор", "Операционные кластеры", "ML-кластеры", "WMS экспорт", "Метрики"
])

with tab1:
    st.header("Обзор данных")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Всего ячеек", f"{len(df):,}")
    col2.metric("Операционных кластеров", df['OpCluster'].nunique())
    col3.metric("ML кластеров", df['Cluster_KMeans'].nunique())
    col4.metric("Заблокировано", f"{df['is_blocked'].sum():,}")
    col5.metric("Карантин", f"{df['is_quarantine'].sum():,}")

    st.subheader("Распределение по операционным кластерам")
    op_counts = df['OpCluster'].value_counts().sort_index()
    op_names = {k: OPERATIONAL_CLUSTERS.get(k, {}).get('name', f'Cluster {k}') for k in op_counts.index}
    colors = [OPERATIONAL_CLUSTERS.get(k, {}).get('color', '#333') for k in op_counts.index]
    fig = px.bar(x=[op_names[k] for k in op_counts.index], y=op_counts.values,
                 title='Операционные кластеры', color=op_counts.index,
                 color_discrete_sequence=colors)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Топ-10 складов")
    top_stores = df['InventLocationId'].value_counts().head(10).reset_index()
    top_stores.columns = ['Склад', 'Ячеек']
    fig = px.bar(top_stores, x='Склад', y='Ячеек', title='Топ складов')
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Операционные кластеры")

    selected_op = st.selectbox("Выберите кластер",
                               sorted(df['OpCluster'].unique()),
                               format_func=lambda x: OPERATIONAL_CLUSTERS.get(x, {}).get('name', f'Cluster {x}'))
    op_df = df[df['OpCluster'] == selected_op]
    op_info = OPERATIONAL_CLUSTERS.get(selected_op, {})

    col1, col2, col3 = st.columns(3)
    col1.metric("Ячеек", f"{len(op_df):,}")
    col2.metric("Доля", f"{len(op_df)/len(df)*100:.1f}%")
    col3.metric("Средний fill_ratio", f"{op_df['fill_ratio'].mean():.2f}")

    if selected_op in recommendations:
        rec = recommendations[f'Cluster_{selected_op}']
        st.info(f"**Роль:** {rec.get('role', 'N/A')}")
        st.info(f"**Правила:** {rec.get('rules', 'N/A')}")
        st.info(f"**Действие:** {rec.get('action', 'N/A')}")

    st.subheader("Fill ratio по кластеру")
    fig = px.histogram(op_df, x='fill_ratio', nbins=30, title='Fill ratio')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("2D визуализация")
    sample = op_df.sample(min(3000, len(op_df)), random_state=42)
    fig = px.scatter(sample, x='AvailPhysical', y='Volume', color='LocationType',
                     title='Ячейки кластера', opacity=0.6)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("ML-кластеры (KMeans)")

    selected_ml = st.selectbox("ML-кластер", sorted(df['Cluster_KMeans'].unique()))
    ml_df = df[df['Cluster_KMeans'] == selected_ml]

    col1, col2, col3 = st.columns(3)
    col1.metric("Ячеек", f"{len(ml_df):,}")
    col2.metric("Средний Volume", f"{ml_df['Volume'].mean():.2f}")
    col3.metric("Средний AvailPhysical", f"{ml_df['AvailPhysical'].mean():.2f}")

    st.subheader("Совпадение ML и операционных кластеров")
    cross = pd.crosstab(df['Cluster_KMeans'], df['OpCluster'], normalize='index')
    fig = px.imshow(cross, title='ML vs Операционные кластеры',
                    labels=dict(x="Операционный", y="ML", color="Доля"))
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("WMS экспорт")

    if wms is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("Всего ячеек", f"{len(wms):,}")
        col2.metric("Manual review", f"{wms['manual_review_flag'].sum():,}")
        col3.metric("Средняя confidence", f"{wms['confidence'].mean():.2f}")

        st.subheader("Распределение по кластерам")
        fig = px.pie(wms, names='cluster_name', title='Кластеры для WMS')
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Пример экспорта")
        st.dataframe(wms.head(20), use_container_width=True)

        csv = wms.to_csv(index=False, sep=';')
        st.download_button("Скачать WMS экспорт (CSV)", csv, "wms_export.csv", "text/csv")
    else:
        st.warning("Файл wms_export.csv не найден. Запустите clusterization.py")

with tab5:
    st.header("Метрики")
    st.json(metrics)
