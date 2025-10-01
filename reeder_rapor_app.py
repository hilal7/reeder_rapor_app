import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import altair as alt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from datetime import datetime, timedelta
from dateutil import parser
import xlrd
import warnings
warnings.filterwarnings("ignore")
import openpyxl

# Sayfa
st.set_page_config(page_title="Reeder Rapor App", layout="wide")
st.title("Reeder Rapor App")
st.sidebar.title("Reeder")

# -------------------------
# Temizleme fonksiyonu
# -------------------------
def temizle(text):
    text = str(text).lower()
    text = ''.join(c for c in text if c.isalnum() or c.isspace())
    return text

# -------------------------
# Logistic Regression Modeli
# -------------------------
@st.cache_data
def train_model(df):
    df = df.copy()
    df['ReeSwap 1. Yetkili Notu'] = df['ReeSwap 1. Yetkili Notu'].astype(str).str.strip()
    train_data = df.dropna(subset=['ReeSwap 1. Yetkili Notu', 'Arıza Türü']).copy()
    train_data['notlar_temiz'] = train_data['ReeSwap 1. Yetkili Notu'].apply(temizle)
    X = train_data['notlar_temiz']
    y = train_data['Arıza Türü']
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000)
    X_vect = vectorizer.fit_transform(X)
    model_lr = LogisticRegression(max_iter=10000)
    model_lr.fit(X_vect, y)
    return vectorizer, model_lr

# -------------------------
# Sidebar
# -------------------------
page = st.sidebar.selectbox("Sayfa Seçin", ["Anasayfa","Veri Girişi", "Veri Arama", "Dashboard"])

# -------------------------
# Anasayfa - Excel yükleme
# -------------------------
if page == "Anasayfa":
    uploaded_file = st.file_uploader("Excel dosyanızı yükleyin", type=["xlsx", "xls"])
    if uploaded_file is not None:
        st.session_state.df = pd.read_excel(uploaded_file)
        st.session_state.df['Date Created'] = pd.to_datetime(st.session_state.df['Date Created'], errors='coerce')
        st.session_state.df['Tamamlanma Tarihi'] = pd.to_datetime(st.session_state.df['Tamamlanma Tarihi'], errors='coerce')
        st.success("Excel yüklendi!")
        st.dataframe(st.session_state.df)

# -------------------------
# Veri Girişi
# -------------------------
elif page == "Veri Girişi":
    st.header("Excel'e Veri Girişi")
    if 'df' not in st.session_state:
        st.warning("Önce Anasayfa'dan Excel yükleyin!")
        st.stop()
    df = st.session_state.df.copy()

    with st.form("veri_giris_formu"):
        st.subheader("Yeni Kayıt Ekle")
        col1, col2 = st.columns(2)

        with col1:
            id_input = st.text_input("ID")
            date_created = st.date_input("Date Created", value=datetime.today())
            ad = st.text_input("Ad")
            note1 = st.text_area("ReeSwap 1. Yetkili Notu")
            note2 = st.text_area("ReeSwap 2. Yetkili Notu")
            note3 = st.text_area("ReeSwap 3. Yetkili Notu")

        with col2:
            eski_model = st.text_input("Eski Cihaz Modeli")
            statu = st.selectbox("Statü",
                                 ["ReeSwap Tamamlandı", "Müşteri Bilgilendirildi",
                                  "ReeSwap Depoda Teslim Alındı", "Diğer"])
            ng_stat = st.text_input("NG CİHAZ STATÜSÜ")
            tamam_tarih = st.date_input("Tamamlanma Tarihi", value=datetime.today())
            swap_tutar = st.number_input("Müşteri Swap Tutarı", min_value=0)
            ariza_tur = st.text_input("Arıza Türü")

        submitted = st.form_submit_button("Kaydet")
        if submitted:
            if id_input.strip() == "":
                st.error("ID alanı boş bırakılamaz!")
            else:
                new_row = {
                    "ID": id_input,
                    "Date Created": pd.to_datetime(date_created),
                    "Ad": ad,
                    "Eski Cihaz Modeli": eski_model,
                    "Statü": statu,
                    "NG CİHAZ STATÜSÜ": ng_stat,
                    "ReeSwap 1. Yetkili Notu": note1,
                    "ReeSwap 2. Yetkili Notu": note2,
                    "ReeSwap 3. Yetkili Notu": note3,
                    "Tamamlanma Tarihi": pd.to_datetime(tamam_tarih),
                    "Müşteri Swap Tutarı": swap_tutar,
                    "Arıza Türü": ariza_tur
                }
                if 'df_veri' not in st.session_state:
                    st.session_state.df_veri = pd.DataFrame(columns=new_row.keys())
                st.session_state.df_veri = pd.concat([st.session_state.df_veri, pd.DataFrame([new_row])],
                                                     ignore_index=True)
                st.session_state.df = pd.concat([st.session_state.df, pd.DataFrame([new_row])], ignore_index=True)
                st.success("Kayıt başarıyla eklendi!")
                st.dataframe(st.session_state.df)

                # Tahmini göster
                vectorizer, model_lr = train_model(st.session_state.df)
                tahmin_lr = model_lr.predict(vectorizer.transform([temizle(note1)]))[0]
                st.info(f"Yeni eklenen kaydın tahmini arıza türü: {tahmin_lr}")


# Veri Arama
# -------------------------
elif page == "Veri Arama":
    st.header("Veri Arama")
    if 'df' not in st.session_state:
        st.warning("Önce Anasayfa'dan Excel yükleyin!")
        st.stop()
    df = st.session_state.df.copy()
    arama = st.text_input("Aranacak ID")

    if st.button("Ara"):
        if arama.strip() == "":
            st.warning("Lütfen bir ID girin!")
        else:
            try:
                id_query = int(arama)
            except ValueError:
                id_query = arama
            row = df[df['ID'] == id_query]
            if not row.empty:
                st.success(f"{id_query} ID'li ürün bulundu:")
                st.dataframe(row)
            else:
                st.error(f"ID {id_query} bulunamadı.")

# -------------------------
elif page == "Dashboard":
    if 'df' not in st.session_state:
        st.warning("Önce Anasayfa'dan Excel yükleyin!")
        st.stop()
    df = st.session_state.df.copy()

    col1, col2 = st.columns(2)
    df['Date Created'] = pd.to_datetime(df['Date Created'], errors='coerce')
    with col1:
        start_date = st.date_input("Başlangıç Tarihi", value=df['Date Created'].dropna().min().date())
    with col2:
        end_date = st.date_input("Bitiş Tarihi", value=df['Date Created'].dropna().max().date())

    if start_date > end_date:
        st.error("Başlangıç tarihi bitiş tarihinden büyük olamaz!")
        st.stop()

    mask = (df['Date Created'].dt.date >= start_date) & (df['Date Created'].dt.date <= end_date)
    filtered_date = df[mask]
    if filtered_date.empty:
        st.warning("Bu tarih aralığında kayıt bulunamadı.")
        st.stop()

    st.subheader("Ürün Listesi")
    st.dataframe(filtered_date, use_container_width=True)

    # -----------------------------
    st.subheader("Model Bazlı Analiz")
    secili_model = st.selectbox("Model seçin", filtered_date["Ad"].unique(), key="model_secim")
    model_df = filtered_date[filtered_date["Ad"] == secili_model].copy()

    # Gauge Chart
    tamam_sayisi = (model_df["Statü"] == "ReeSwap Tamamlandı").sum()
    toplam_sayisi = len(model_df)
    tamamlanma_orani = round((tamam_sayisi / toplam_sayisi) * 100, 2) if toplam_sayisi > 0 else 0
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=tamamlanma_orani,
        title={'text': f"{secili_model} Tamamlanma %"},
        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': 'green'}}
    ))
    cola, colb = st.columns(2)
    with cola:
        st.plotly_chart(fig_gauge, use_container_width=True)
    # Pie Chart
    tamamlanmadi = toplam_sayisi - tamam_sayisi
    durum_df = pd.DataFrame({"Durum": ["Tamamlandı", "Tamamlanmadı"], "Sayı": [tamam_sayisi, tamamlanmadi]})
    fig_pie = px.pie(durum_df, names="Durum", values="Sayı", title=f"{secili_model} - ReeSwap Tamamlanma Durumu")
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    with colb:
        st.plotly_chart(fig_pie, use_container_width=True)

    # Ortalama Swap Tutarı
    model_df["Müşteri Swap Tutarı"] = pd.to_numeric(model_df["Müşteri Swap Tutarı"], errors="coerce")
    model_df["Ay"] = model_df["Date Created"].dt.to_period("M").dt.to_timestamp()
    ortalama_df = model_df.groupby("Ay")["Müşteri Swap Tutarı"].mean().reset_index()
    fig_line = px.line(ortalama_df, x="Ay", y="Müşteri Swap Tutarı", markers=True,
                       title=f"{secili_model} - Ortalama Swap Tutarı")
    st.plotly_chart(fig_line, use_container_width=True)

    # Toplam Swap Tutarı
    toplam_df = model_df.groupby("Ay")["Müşteri Swap Tutarı"].sum().reset_index()
    fig_line2 = px.line(toplam_df, x="Ay", y="Müşteri Swap Tutarı", markers=True,
                        title=f"{secili_model} - Toplam Swap Tutarı")
    st.plotly_chart(fig_line2, use_container_width=True)

    # -----------------------------
    # Tüm modeller için tamamlanma oranı (fig5)
    tamamlanma_df = filtered_date.groupby("Ad").apply(
        lambda x: (x["Statü"] == "ReeSwap Tamamlandı").sum() / len(x) * 100
    ).reset_index(name="Tamamlanma Oranı")
    tamamlanma_df = tamamlanma_df.sort_values(by="Tamamlanma Oranı", ascending=False)
    fig5 = px.bar(tamamlanma_df, x="Tamamlanma Oranı", y="Ad", orientation='h',
                  title="Tüm Modellerin Tamamlanma Yüzdeleri")
    st.plotly_chart(fig5, use_container_width=True)

    # -----------------------------
    model_stats = (
        filtered_date.groupby("Ad")
        .agg(Toplam=("Ad", "count"),
             Tamamlanan=("Statü", lambda x: (x == "ReeSwap Tamamlandı").sum()))
        .reset_index()
    )
    model_stats["Tamamlanma %"] = (model_stats["Tamamlanan"] / model_stats["Toplam"]) * 100
    fig = px.bar(model_stats, x="Tamamlanma %", y="Ad", orientation="h",
                 text="Tamamlanma %", range_x=[0, 100],
                 color="Tamamlanma %", color_continuous_scale="Teal")
    st.plotly_chart(fig, use_container_width=True)
    # -----------------------------
    # Arıza Türüne Göre Swap Tutarı Analizi
    filtered_date["Müşteri Swap Tutarı"] = pd.to_numeric(filtered_date["Müşteri Swap Tutarı"], errors="coerce")
    # Ortalama swap tutarı
    ariza_ortalama = (
        filtered_date.groupby("Arıza Türü")["Müşteri Swap Tutarı"]
        .mean()
        .reset_index()
        .sort_values(by="Müşteri Swap Tutarı", ascending=False)
    )
    fig_ariza_mean = px.bar(
        ariza_ortalama,
        x="Müşteri Swap Tutarı",
        y="Arıza Türü",
        orientation="h",
        text="Müşteri Swap Tutarı",
        title="Arıza Türlerine Göre Ortalama Swap Tutarı",
        color="Müşteri Swap Tutarı",
        color_continuous_scale="Blues"
    )
    st.plotly_chart(fig_ariza_mean, use_container_width=True)
    # Toplam swap tutarı
    ariza_toplam = (
        filtered_date.groupby("Arıza Türü")["Müşteri Swap Tutarı"]
        .sum()
        .reset_index()
        .sort_values(by="Müşteri Swap Tutarı", ascending=False)
    )
    fig_ariza_sum = px.bar(
        ariza_toplam,
        x="Müşteri Swap Tutarı",
        y="Arıza Türü",
        orientation="h",
        text="Müşteri Swap Tutarı",
        title="Arıza Türlerine Göre Toplam Swap Tutarı",
        color="Müşteri Swap Tutarı",
        color_continuous_scale="Oranges"
    )
    st.plotly_chart(fig_ariza_sum, use_container_width=True)

