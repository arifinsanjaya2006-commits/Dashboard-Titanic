import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import altair as alt
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# =========================
# KONFIGURASI APLIKASI
# =========================
st.set_page_config(
    page_title="Dashboard Analisis Titanic",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Dashboard Analisis Dataset Titanic")
st.caption("Visualisasi data dan prediksi keselamatan penumpang menggunakan Machine Learning")

# =========================
# MEMBACA DATASET
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("train 2.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "File train_2.csv tidak ditemukan. Letakkan file CSV di folder yang sama "
        "dengan main.py, lalu jalankan aplikasi kembali."
    )
    st.stop()

# =========================
# NAVIGASI SIDEBAR
# =========================
menu = st.sidebar.radio(
    "Pilih halaman:",
    [
        "1. Dashboard",
        "2. Menampilkan Data",
        "3. Menampilkan Grafik",
        "4. Pemodelan Klasifikasi"
    ]
)

# Kolom yang dipakai pada analisis dan pemodelan
fitur_semua = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
fitur_semua = [kolom for kolom in fitur_semua if kolom in df.columns]


# =========================
# 1. DASHBOARD
# =========================
if menu == "1. Dashboard":
    st.header("Ringkasan Dataset Titanic")
    st.write(
        "Dashboard ini digunakan untuk melihat gambaran umum penumpang Titanic, "
        "mengeksplorasi data, dan mencoba model prediksi keselamatan."
    )

    total = len(df)
    selamat = int(df["Survived"].sum()) if "Survived" in df.columns else 0
    tidak_selamat = total - selamat
    rata_usia = df["Age"].mean() if "Age" in df.columns else 0
    rata_fare = df["Fare"].mean() if "Fare" in df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Penumpang", f"{total:,}")
    c2.metric("Penumpang Selamat", f"{selamat:,}")
    c3.metric("Rata-rata Usia", f"{rata_usia:.1f} tahun")
    c4.metric("Rata-rata Tarif", f"{rata_fare:.2f}")

    st.subheader("Perbandingan Status Keselamatan")
    if "Survived" in df.columns:
        status = df["Survived"].value_counts().rename(
            index={0: "Tidak Selamat", 1: "Selamat"}
        )
        st.bar_chart(status)

    st.subheader("Informasi Dataset")
    st.write(f"Jumlah baris: **{df.shape[0]}**")
    st.write(f"Jumlah kolom: **{df.shape[1]}**")
    st.write("Daftar kolom:")
    st.write(", ".join(df.columns.astype(str)))


# =========================
# 2. MENAMPILKAN DATA
# =========================
elif menu == "2. Menampilkan Data":
    st.header("Menampilkan Data Penumpang")

    st.subheader("Ringkasan Data")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Penumpang", len(df))
    c2.metric(
        "Selamat",
        int(df["Survived"].sum()) if "Survived" in df.columns else 0
    )
    c3.metric(
        "Rata-rata Usia",
        f"{df['Age'].mean():.1f}" if "Age" in df.columns else "-"
    )
    c4.metric(
        "Rata-rata Fare",
        f"{df['Fare'].mean():.1f}" if "Fare" in df.columns else "-"
    )

    st.subheader("Tabel Data Penumpang")
    st.dataframe(df, use_container_width=True, height=350)

    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    st.subheader("Jumlah Data Kosong")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        st.dataframe(
            missing.rename("Jumlah Nilai Kosong").to_frame(),
            use_container_width=True
        )
    else:
        st.success("Tidak ditemukan nilai kosong pada dataset.")


# =========================
# 3. MENAMPILKAN GRAFIK
# =========================
elif menu == "3. Menampilkan Grafik":
    st.header("Visualisasi Data Titanic")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Garis & Area", "Grafik Batang", "Histogram", "Scatter Plot", "Plotly"]
    )

    with tab1:
        st.subheader("Grafik Garis: Fare berdasarkan PassengerId")
        if {"PassengerId", "Fare"}.issubset(df.columns):
            st.line_chart(df.set_index("PassengerId")[["Fare"]])
        else:
            st.warning("Kolom PassengerId atau Fare tidak tersedia.")

        st.subheader("Grafik Area: Usia Penumpang")
        if {"PassengerId", "Age"}.issubset(df.columns):
            st.area_chart(df.set_index("PassengerId")[["Age"]])
        else:
            st.warning("Kolom PassengerId atau Age tidak tersedia.")

    with tab2:
        if "Pclass" in df.columns:
            st.subheader("Jumlah Penumpang Berdasarkan Kelas")
            st.bar_chart(df["Pclass"].value_counts().sort_index())

        if {"Sex", "Survived"}.issubset(df.columns):
            st.subheader("Rata-rata Keselamatan Berdasarkan Jenis Kelamin")
            survival_sex = df.groupby("Sex")["Survived"].mean()
            st.bar_chart(survival_sex)

    with tab3:
        st.subheader("Histogram Usia Penumpang")
        if "Age" in df.columns:
            fig, ax = plt.subplots()
            ax.hist(
                df["Age"].dropna(),
                bins=15,
                edgecolor="white"
            )
            ax.set_xlabel("Usia")
            ax.set_ylabel("Jumlah Penumpang")
            ax.set_title("Distribusi Usia Penumpang Titanic")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("Kolom Age tidak tersedia.")

    with tab4:
        st.subheader("Scatter Plot: Usia vs Fare")
        if {"Age", "Fare", "Sex", "PassengerId", "Pclass"}.issubset(df.columns):
            chart = (
                alt.Chart(df.dropna(subset=["Age", "Fare"]))
                .mark_circle(size=70)
                .encode(
                    x=alt.X("Age:Q", title="Usia"),
                    y=alt.Y("Fare:Q", title="Tarif"),
                    color=alt.Color("Sex:N", title="Jenis Kelamin"),
                    tooltip=["PassengerId", "Sex", "Pclass", "Age", "Fare"]
                )
                .interactive()
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.warning("Kolom yang dibutuhkan untuk scatter plot tidak lengkap.")

    with tab5:
        st.subheader("Tingkat Keselamatan Berdasarkan Kelas dan Jenis Kelamin")
        if {"Pclass", "Sex", "Survived"}.issubset(df.columns):
            grouped = (
                df.groupby(["Pclass", "Sex"])["Survived"]
                .mean()
                .reset_index()
            )
            fig = px.bar(
                grouped,
                x="Pclass",
                y="Survived",
                color="Sex",
                barmode="group",
                labels={
                    "Pclass": "Kelas Tiket",
                    "Survived": "Rata-rata Tingkat Keselamatan",
                    "Sex": "Jenis Kelamin"
                }
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Kolom Pclass, Sex, atau Survived tidak tersedia.")


# =========================
# 4. PEMODELAN KLASIFIKASI
# =========================
elif menu == "4. Pemodelan Klasifikasi":
    st.header("Pemodelan Prediksi Keselamatan")
    st.write(
        "Model memprediksi apakah penumpang selamat (Survived = 1) "
        "atau tidak selamat (Survived = 0)."
    )

    if "Survived" not in df.columns:
        st.error("Kolom target Survived tidak ditemukan pada dataset.")
        st.stop()

    fitur = st.multiselect(
        "Pilih fitur untuk pemodelan:",
        fitur_semua,
        default=fitur_semua
    )

    algo = st.selectbox(
        "Pilih algoritma:",
        ["Decision Tree", "Random Forest"]
    )

    if algo == "Decision Tree":
        param = st.slider("Max depth (kedalaman pohon)", 2, 10, 5)
    else:
        param = st.slider("Jumlah pohon (n_estimators)", 20, 200, 100, step=20)

    if len(fitur) < 2:
        st.warning("Pilih minimal 2 fitur sebelum menjalankan model.")
    else:
        if st.button("Jalankan Model", type="primary"):
            data = df[fitur + ["Survived"]].copy()

            # Mengisi nilai kosong hanya pada kolom yang dipilih
            for kolom in fitur:
                if data[kolom].isna().any():
                    if pd.api.types.is_numeric_dtype(data[kolom]):
                        nilai_pengganti = data[kolom].median()
                    else:
                        modus = data[kolom].mode()
                        nilai_pengganti = modus.iloc[0] if not modus.empty else "Unknown"
                    data[kolom] = data[kolom].fillna(nilai_pengganti)

            # Mengubah fitur kategori menjadi kolom numerik
            X = pd.get_dummies(data[fitur], drop_first=True)
            y = data["Survived"]

            Xtr, Xte, ytr, yte = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )

            if algo == "Decision Tree":
                model = DecisionTreeClassifier(
                    max_depth=param,
                    random_state=42
                )
            else:
                model = RandomForestClassifier(
                    n_estimators=param,
                    random_state=42
                )

            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            akurasi = accuracy_score(yte, pred)

            st.success(f"Akurasi data uji: {akurasi:.3f} ({akurasi * 100:.1f}%)")

            st.subheader("Confusion Matrix")
            cm = confusion_matrix(yte, pred)
            cm_df = pd.DataFrame(
                cm,
                index=["Aktual Tidak Selamat", "Aktual Selamat"],
                columns=["Prediksi Tidak Selamat", "Prediksi Selamat"]
            )
            st.dataframe(cm_df, use_container_width=True)

            st.subheader("Pentingnya Fitur")
            if hasattr(model, "feature_importances_"):
                importance = pd.Series(
                    model.feature_importances_,
                    index=X.columns
                ).sort_values()
                fig = px.bar(
                    importance,
                    orientation="h",
                    labels={"value": "Nilai Pentingnya Fitur", "index": "Fitur"},
                    title="Feature Importance"
                )
                st.plotly_chart(fig, use_container_width=True)

            st.info(
                "Catatan: hasil akurasi dapat berubah jika dataset atau pembagian "
                "data latih dan data uji berbeda."
            )

st.sidebar.markdown("---")
st.sidebar.caption("Proyek Machine Learning - Dataset Titanic")
