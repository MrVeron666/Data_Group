# -*- coding: utf-8 -*-
# Streamlit-приложение: AI для цифровой экономики и финансовой аналитики
# Полностью на русском языке с галочками панели управления

import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import joblib
import datetime

# --- Настройки ---
DATA_PATH = "track 1 digital economy kz.csv"
OUT_DIR = "ai_digital_economy_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

st.set_page_config(layout="wide", page_title="AI — Цифровая экономика")
st.title("AI-система для финансовой аналитики, прогнозирования и автоматизации бизнеса")

# --- Функция загрузки данных ---
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    return df

try:
    df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Датасет не найден по пути: {DATA_PATH}")
    st.stop()

# --- Определяем колонку с суммой ---
amount_col = next((c for c in df.columns if 'amount' in c.lower() or 'sum' in c.lower()), None)

# --- Sidebar ---
st.sidebar.header("Настройки и действия")
st.sidebar.markdown("Путь к датасету:")
st.sidebar.write(DATA_PATH)

# Галочки панели управления
show_revenue = st.sidebar.checkbox("Динамика выручки по месяцам", value=True)
show_retention = st.sidebar.checkbox("Retention по сегментам", value=True)
show_channels = st.sidebar.checkbox("Сравнение каналов", value=True)

train_models_btn = st.sidebar.button("Обучить модели")
run_anomaly_btn = st.sidebar.button("Запустить детектор аномалий")
export_report_btn = st.sidebar.button("Сохранить отчёт")

# --- Превью данных ---
st.subheader("Данные (первые 10 строк)")
st.dataframe(df.head(10))

st.subheader("Краткая статистика")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Количество строк", len(df))
with col2:
    if amount_col:
        st.metric("Общая выручка", f"{df[amount_col].sum():.2f}")
    else:
        st.metric("Общая выручка", "-")
with col3:
    st.metric("Города", df['city'].nunique() if 'city' in df.columns else "-")

# --- Динамика выручки ---
if show_revenue and amount_col and 'date' in df.columns:
    st.subheader("Динамика выручки по месяцам")
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df_rev = df.dropna(subset=['date'])
    # 'MS' (начало месяца) работает и в старых, и в новых версиях pandas;
    # 'M' в pandas 3 удалён и вызывает ошибку
    rev = df_rev.set_index('date').resample('MS')[amount_col].sum()
    fig, ax = plt.subplots(figsize=(10,3))
    ax.plot(rev.index, rev.values)
    ax.set_title("Выручка по месяцам")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Выручка")
    st.pyplot(fig)

# --- Retention ---
if show_retention and 'customer_segment' in df.columns and 'date' in df.columns:
    st.subheader("Retention по сегментам")
    df_c = df[['customer_segment','date']].copy()
    df_c['date'] = pd.to_datetime(df_c['date'], errors='coerce')
    df_c = df_c.dropna(subset=['date'])
    df_c['month'] = df_c['date'].dt.to_period('M')
    cohorts = df_c.groupby('customer_segment')['month'].nunique().reset_index().rename(columns={'month':'active_months'})
    bins = [0,1,3,6,1000]
    labels = ['1','2-3','4-6','7+']
    cohorts['segment'] = pd.cut(cohorts['active_months'], bins=bins, labels=labels)
    st.bar_chart(cohorts['segment'].value_counts().sort_index())

# --- Сравнение каналов ---
if show_channels and 'channel' in df.columns and amount_col:
    st.subheader("Сравнение каналов")
    ch = df.groupby('channel')[amount_col].agg(['sum','count']).reset_index().sort_values('sum', ascending=False)
    st.table(ch)
    st.bar_chart(ch.set_index('channel')['sum'])

# --- Обучение моделей ---
label_encoders = {}
if train_models_btn:
    st.info("Начало обучения моделей...")
    df_model = df.copy()
    if 'date' in df_model.columns:
        df_model['date'] = pd.to_datetime(df_model['date'], errors='coerce')
        df_model = df_model.dropna(subset=['date'])
        df_model['month'] = df_model['date'].dt.month
        df_model['weekday'] = df_model['date'].dt.weekday

    # Кодируем категориальные признаки
    for c in ['channel','city','customer_segment']:
        if c in df_model.columns:
            le = LabelEncoder()
            df_model[c+'_enc'] = le.fit_transform(df_model[c].astype(str))
            label_encoders[c] = le

    # Регрессия по сумме
    if amount_col:
        feature_cols = [f for f in ['month','weekday','channel_enc','city_enc','customer_segment_enc'] if f in df_model.columns]
        if feature_cols:
            X = df_model[feature_cols].fillna(0)
            y = df_model[amount_col].fillna(0)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            regr = RandomForestRegressor(n_estimators=100, random_state=42)
            regr.fit(X_train, y_train)
            y_pred = regr.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            st.success(f"Регрессия RMSE: {rmse:.2f}")
            joblib.dump(regr, os.path.join(OUT_DIR,'rf_regressor_amount.joblib'))
        else:
            st.warning("Недостаточно признаков для обучения регрессии")

    # Классификация возвратов
    refund_col = next((c for c in df.columns if 'refund' in c.lower() or 'cancel' in c.lower() or 'returned' in c.lower()), None)
    if refund_col:
        df_model['is_refund'] = df_model[refund_col].astype(str).str.lower().isin(
            ['true','yes','1','refund','reversed','cancel','cancelled']).astype(int)
        y = df_model['is_refund']
        clf_feats = [f for f in feature_cols if f in df_model.columns]
        if clf_feats and y.nunique()>1:
            X = df_model[clf_feats].fillna(0)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            st.success(f"Классификатор возвратов точность: {acc:.3f}")
            joblib.dump(clf, os.path.join(OUT_DIR,'rf_classifier_refund.joblib'))
        else:
            st.info("Недостаточно данных для классификатора возвратов")

    st.success(f"Обучение моделей завершено. Модели сохранены в папке {OUT_DIR}")

# --- Детектор аномалий ---
if run_anomaly_btn:
    st.info("Запуск детектора аномалий")
    df_model = df.copy()
    if 'date' in df_model.columns:
        df_model['date'] = pd.to_datetime(df_model['date'], errors='coerce')
        df_model = df_model.dropna(subset=['date'])
        df_model['month'] = df_model['date'].dt.month
        df_model['weekday'] = df_model['date'].dt.weekday
    if 'channel' in df_model.columns:
        df_model['channel_enc'] = LabelEncoder().fit_transform(df_model['channel'].astype(str))

    iso_feats = [f for f in ['month','weekday','channel_enc'] if f in df_model.columns]
    if iso_feats:
        iso_X = df_model[iso_feats].fillna(0)
        iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
        iso.fit(iso_X)
        df_model['anomaly_score'] = iso.decision_function(iso_X)
        df_model['is_suspicious'] = (iso.predict(iso_X) == -1).astype(int)
        suspicious = df_model[df_model['is_suspicious']==1]
        st.write("Найдено подозрительных транзакций:", len(suspicious))
        st.dataframe(suspicious.head(50))
        suspicious.to_csv(os.path.join(OUT_DIR,'suspicious_iso_examples.csv'), index=False)
        joblib.dump(iso, os.path.join(OUT_DIR,'isolation_forest.joblib'))
    else:
        st.warning("Недостаточно признаков для детектора аномалий")

# --- Сохранение отчёта ---
if export_report_btn:
    st.info("Генерация отчёта")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    report_md = f"""# Отчёт: AI-система для финансовой аналитики — Prototype\n
**Дата сборки:** {now} UTC\n
## Архитектура
- Источник: CSV-файл
- ETL/Preprocessing: pandas, генерация признаков (месяц, weekday, кодирование категорий)
- ML: RandomForest (регрессия, классификация), IsolationForest
- UI: Streamlit
- Артефакты: {OUT_DIR}\n
## Подход
1. Загрузка и валидация данных
2. EDA: динамика выручки, ретеншн, сравнение каналов
3. Обучение моделей
4. Детекция аномалий
## Ограничения
- Простейшие признаки, требуется расширение
- Не сбалансированные метки могут снижать качество классификаторов
- IsolationForest требует ручной проверки
"""
    report_path = os.path.join(OUT_DIR,'report_architecture.md')
    with open(report_path,'w', encoding='utf-8') as f:
        f.write(report_md)
    st.success(f"Отчёт сохранён по пути: {os.path.abspath(report_path)}")

st.markdown("---")
st.caption(f"Папка с результатами: {os.path.abspath(OUT_DIR)}")
