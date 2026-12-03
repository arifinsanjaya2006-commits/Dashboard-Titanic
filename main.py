from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
    cross_val_score, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# =========================
# KONFIGURASI APLIKASI
# =========================
st.set_page_config(
    page_title="Klasifikasi Keselamatan Penumpang Titanic",
    page_icon="🚢",
    layout="wide",
)

CSV_PATH = Path(__file__).parent / "train 2.csv"

LABEL = {0: "Tidak Selamat", 1: "Selamat"}
WARNA = {"Tidak Selamat": "#B3261E", "Selamat": "#1F4E79"}
PELABUHAN = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}

ALGORITMA = ["Logistic Regression", "KNN", "SVM", "Decision Tree", "Random Forest"]
PARAM_DEFAULT = {
    "Logistic Regression": 1.0, "KNN": 5, "SVM": 1.0,
    "Decision Tree": 4, "Random Forest": 100,
}
NAMA_TUNED = "SVM (Hasil Optimasi)"

FITUR = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
    "Embarked_C", "Embarked_Q", "Embarked_S",
]
FITUR_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
KOLOM_WAJIB = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

KAMUS_DATA = pd.DataFrame(
    [
        ("PassengerId", "ID unik penumpang", "Tidak dipakai (hanya identitas)"),
        ("Survived", "Status keselamatan (0 = tidak selamat, 1 = selamat)", "Target"),
        ("Pclass", "Kelas tiket (1 = atas, 2 = menengah, 3 = bawah)", "Fitur"),
        ("Name", "Nama penumpang", "Tidak dipakai"),
        ("Sex", "Jenis kelamin (male / female)", "Fitur (di-encode)"),
        ("Age", "Usia dalam tahun", "Fitur (kosong diisi median)"),
        ("SibSp", "Jumlah saudara / pasangan di kapal", "Fitur"),
        ("Parch", "Jumlah orang tua / anak di kapal", "Fitur"),
        ("Ticket", "Nomor tiket", "Tidak dipakai"),
        ("Fare", "Tarif tiket", "Fitur"),
        ("Cabin", "Nomor kabin", "Tidak dipakai (77% kosong)"),
        ("Embarked", "Pelabuhan naik (S, C, Q)", "Fitur (one-hot)"),
    ],
    columns=["Kolom", "Keterangan", "Peran"],
)



# =========================
# TEMA (putih, navy, emas ala White Star Line)
# =========================
px.defaults.template = "plotly_white"
px.defaults.color_continuous_scale = px.colors.sequential.Blues
px.defaults.color_discrete_sequence = ["#1F4E79", "#B3261E", "#C9A227", "#5B8DB8", "#7A8CA5"]

CSS = """
<style>
:root{--navy:#0B2545;--blue:#1F4E79;--sky:#EAF1F8;--line:#DCE6F2;--gold:#C9A227;--muted:#5B6F8A;}
.stApp{background:#FFFFFF;}
.block-container{padding-top:1.2rem;max-width:1200px;}
footer{visibility:hidden;}
[data-testid="stHeader"]{background:transparent;}

/* Sidebar */
[data-testid="stSidebar"]{background:#F6F9FC;border-right:1px solid var(--line);}
[data-testid="stSidebarNav"]::before{content:"⚓  RMS TITANIC";display:block;padding:1.2rem 1rem .4rem;
  font-family:Georgia,'Times New Roman',serif;font-weight:700;letter-spacing:.16em;font-size:.95rem;color:var(--navy);}
[data-testid="stNavSectionHeader"]{color:var(--muted)!important;text-transform:uppercase;letter-spacing:.08em;font-size:.72rem!important;font-weight:700;}
[data-testid="stSidebarNav"] a[aria-current="page"],
a[data-testid="stSidebarNavLink"][aria-current="page"]{background:#E3ECF6!important;border-left:3px solid var(--gold);}
[data-testid="stSidebarNav"] a[aria-current="page"] *,
a[data-testid="stSidebarNavLink"][aria-current="page"] *{color:var(--navy)!important;font-weight:600;}

/* Judul */
h1,h2,h3,h4{color:var(--navy)!important;font-family:Georgia,'Times New Roman',serif;}
h2{border-bottom:2px solid var(--line);padding-bottom:.35rem;margin-bottom:.8rem;}

/* Kartu metrik */
[data-testid="stMetric"]{background:#FFFFFF;border:1px solid var(--line);border-left:4px solid var(--blue);
  border-radius:12px;padding:.8rem 1rem;box-shadow:0 2px 8px rgba(11,37,69,.06);}
[data-testid="stMetricLabel"]{color:var(--muted);}
[data-testid="stMetricValue"]{color:var(--navy);font-family:Georgia,'Times New Roman',serif;}

/* Tombol */
.stButton>button,.stDownloadButton>button{border-radius:8px;font-weight:600;border:1px solid var(--blue);}
.stButton>button[kind="primary"]{background:var(--navy);border-color:var(--navy);color:#FFFFFF;}
.stButton>button[kind="primary"]:hover{background:#163A6B;border-color:#163A6B;color:#FFFFFF;}

/* Tab, grafik, tabel, notifikasi */
[data-baseweb="tab-highlight"]{background-color:var(--navy)!important;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--navy);font-weight:700;}
[data-testid="stPlotlyChart"]{border:1px solid var(--line);border-radius:12px;padding:.4rem;background:#FFFFFF;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px;}
[data-testid="stAlert"]{border-radius:10px;}

/* Banner */
.banner{display:flex;align-items:center;justify-content:space-between;gap:1rem;
  background:linear-gradient(120deg,#FFFFFF 0%,#EEF4FA 60%,#DCE9F5 100%);
  border:1px solid var(--line);border-bottom:4px solid var(--navy);border-radius:14px;
  padding:1.1rem 1.6rem;margin-bottom:1.4rem;box-shadow:0 3px 12px rgba(11,37,69,.07);}
.banner .brand{font-size:.72rem;letter-spacing:.3em;color:var(--gold);font-weight:700;}
.banner h1{margin:.15rem 0 .2rem 0;padding:0;font-size:1.65rem;line-height:1.25;color:var(--navy);}
.banner p{margin:0;color:var(--muted);font-size:.92rem;}
.banner svg{flex:0 0 auto;width:330px;max-width:38%;height:auto;}
@media (max-width:760px){.banner{flex-direction:column;align-items:flex-start;}.banner svg{max-width:100%;width:100%;}}

/* Kartu fakta */
.fakta-row{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin:.4rem 0 1.2rem 0;}
.fakta{background:#F6F9FC;border:1px solid var(--line);border-top:3px solid var(--gold);border-radius:12px;padding:.9rem 1rem;}
.fakta b{display:block;color:var(--navy);font-family:Georgia,'Times New Roman',serif;font-size:1.15rem;}
.fakta span{color:var(--muted);font-size:.88rem;}
@media (max-width:760px){.fakta-row{grid-template-columns:1fr;}}
</style>
"""

KAPAL_SVG = """
<svg viewBox="0 0 420 130" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi kapal Titanic">
<ellipse cx="148" cy="8" rx="16" ry="6" fill="#C9D6E4" opacity=".7"/>
<ellipse cx="170" cy="2" rx="12" ry="4" fill="#DCE6F2" opacity=".8"/>
<line x1="92" y1="24" x2="92" y2="64" stroke="#44546A" stroke-width="2"/>
<line x1="326" y1="30" x2="326" y2="64" stroke="#44546A" stroke-width="2"/>
<g>
<rect x="132" y="22" width="20" height="34" fill="#D9A441"/><rect x="132" y="22" width="20" height="7" fill="#111827"/>
<rect x="172" y="22" width="20" height="34" fill="#D9A441"/><rect x="172" y="22" width="20" height="7" fill="#111827"/>
<rect x="212" y="22" width="20" height="34" fill="#D9A441"/><rect x="212" y="22" width="20" height="7" fill="#111827"/>
<rect x="252" y="22" width="20" height="34" fill="#D9A441"/><rect x="252" y="22" width="20" height="7" fill="#111827"/>
</g>
<rect x="104" y="52" width="210" height="14" rx="2" fill="#FFFFFF" stroke="#9DB2CE"/>
<rect x="78" y="66" width="262" height="18" rx="2" fill="#FFFFFF" stroke="#9DB2CE"/>
<line x1="86" y1="75" x2="332" y2="75" stroke="#9DB2CE" stroke-width="4" stroke-dasharray="2 5"/>
<polygon points="28,84 392,84 374,106 52,106" fill="#0B2545"/>
<polygon points="28,84 392,84 390,88 30,88" fill="#FFFFFF"/>
<polygon points="52,106 374,106 370,111 56,111" fill="#B3261E"/>
<path d="M0 118 Q35 108 70 118 T140 118 T210 118 T280 118 T350 118 T420 118 V130 H0 Z" fill="#CFE0F1"/>
<path d="M0 124 Q35 116 70 124 T140 124 T210 124 T280 124 T350 124 T420 124 V130 H0 Z" fill="#A9C6E3"/>
</svg>
"""


def terapkan_tema():
    st.markdown(CSS, unsafe_allow_html=True)


def banner():
    st.markdown(
        '<div class="banner"><div>'
        '<div class="brand">RMS TITANIC · 1912</div>'
        '<h1>Sistem Klasifikasi Keselamatan Penumpang</h1>'
        '<p>Prediksi penumpang selamat atau tidak dengan Machine Learning</p>'
        f'</div>{KAPAL_SVG}</div>',
        unsafe_allow_html=True,
    )


# =========================
# DATA
# =========================
def olah(raw, age_med, fare_med, emb_mode):
    """Preprocessing: isi nilai kosong lalu encoding. Dipakai untuk data latih dan CSV unggahan."""
    d = raw.copy()
    d["Age"] = pd.to_numeric(d["Age"], errors="coerce").fillna(age_med)
    d["Fare"] = pd.to_numeric(d["Fare"], errors="coerce").fillna(fare_med)

    emb = d["Embarked"].astype(str).str.strip().str.upper()
    d["Embarked"] = emb.where(emb.isin(PELABUHAN), emb_mode)

    sex = d["Sex"].astype(str).str.strip().str.lower().map(
        {"male": 0, "female": 1, "0": 0, "1": 1, "0.0": 0, "1.0": 1}
    )
    if sex.isna().any():
        raise ValueError("Kolom Sex harus berisi male/female (atau 0/1).")
    d["Sex"] = sex

    for c in ["Pclass", "SibSp", "Parch"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
        if d[c].isna().any():
            raise ValueError(f"Kolom {c} harus berisi angka dan tidak boleh kosong.")

    for p in PELABUHAN:
        d[f"Embarked_{p}"] = (d["Embarked"] == p).astype(int)
    return d


@st.cache_data
def load_data():
    raw = pd.read_csv(CSV_PATH)
    stat = {
        "age_med": float(raw["Age"].median()),
        "fare_med": float(raw["Fare"].median()),
        "emb_mode": raw["Embarked"].mode()[0],
    }
    d = olah(raw, stat["age_med"], stat["fare_med"], stat["emb_mode"])
    d["diagnosis"] = d["Survived"].map(LABEL)
    d["Kelas"] = d["Pclass"].map({1: "Kelas 1", 2: "Kelas 2", 3: "Kelas 3"})
    d["Jenis Kelamin"] = d["Sex"].map({0: "Laki-laki", 1: "Perempuan"})
    return raw, d, stat


raw, df, STAT = load_data()


# =========================
# MODEL
# =========================
def pilih_algoritma(prefix):
    """Widget pilih algoritma + parameter utamanya."""
    opsi = ALGORITMA + ([NAMA_TUNED] if "svm_best" in st.session_state else [])
    algo = st.selectbox("Pilih algoritma:", opsi, key=f"{prefix}_algo")
    if algo == "Logistic Regression":
        param = st.slider("C (kekuatan regularisasi)", 0.01, 10.0, 1.0, key=f"{prefix}_p")
    elif algo == "KNN":
        param = st.slider("Jumlah tetangga (k)", 1, 25, 5, key=f"{prefix}_p")
    elif algo == "SVM":
        param = st.slider("C (kekuatan regularisasi)", 0.1, 10.0, 1.0, key=f"{prefix}_p")
    elif algo == "Decision Tree":
        param = st.slider("Max depth", 2, 10, 4, key=f"{prefix}_p")
    elif algo == "Random Forest":
        param = st.slider("Jumlah pohon", 20, 300, 100, step=20, key=f"{prefix}_p")
    else:
        bp = st.session_state["svm_best"]
        st.info(f"Memakai parameter hasil optimasi: kernel = {bp['kernel']}, C = {bp['C']}, gamma = {bp['gamma']}")
        param = None
    return algo, param


def buat_model(algo, param, pca_n=None):
    if algo == "Logistic Regression":
        clf = LogisticRegression(C=param, max_iter=2000)
    elif algo == "KNN":
        clf = KNeighborsClassifier(n_neighbors=param)
    elif algo == "SVM":
        clf = SVC(C=param, probability=True, random_state=42)
    elif algo == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=param, random_state=42)
    elif algo == "Random Forest":
        clf = RandomForestClassifier(n_estimators=param, random_state=42)
    else:
        bp = st.session_state["svm_best"]
        clf = SVC(kernel=bp["kernel"], C=bp["C"], gamma=bp["gamma"],
                  probability=True, random_state=42)

    langkah = [StandardScaler()]
    if pca_n:
        langkah.append(PCA(n_components=pca_n, random_state=42))
    langkah.append(clf)
    return make_pipeline(*langkah)


def bagi(fitur):
    X, y = df[list(fitur)], df["Survived"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def latih(fitur, algo, param, pca_n=None):
    Xtr, Xte, ytr, yte = bagi(fitur)
    model = buat_model(algo, param, pca_n)
    model.fit(Xtr, ytr)
    return model, Xte, yte


@st.cache_data(show_spinner=False)
def bandingkan(fitur):
    """Bandingkan 5 algoritma (parameter default) pada fitur yang sama."""
    fitur = list(fitur)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    baris = []
    for algo, param in PARAM_DEFAULT.items():
        model, Xte, yte = latih(fitur, algo, param)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        skor_cv = cross_val_score(buat_model(algo, param), df[fitur], df["Survived"], cv=cv)
        baris.append({
            "Algoritma": algo,
            "Akurasi Uji": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred),
            "Recall": recall_score(yte, pred),
            "F1-score": f1_score(yte, pred),
            "ROC AUC": roc_auc_score(yte, proba),
            "Akurasi CV (5-fold)": skor_cv.mean(),
        })
    return pd.DataFrame(baris)


@st.cache_data(show_spinner=False)
def akurasi_per_komponen():
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    baris = []
    for k in range(1, len(FITUR) + 1):
        m = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=42), SVC(random_state=42))
        s = cross_val_score(m, df[FITUR], df["Survived"], cv=cv)
        baris.append({"Jumlah Komponen": k, "Akurasi CV": s.mean()})
    return pd.DataFrame(baris)


# =========================
# 1. BERANDA
# =========================
def beranda():
    st.header("Beranda")
    st.write(
        "Aplikasi ini memprediksi apakah seorang penumpang **RMS Titanic** selamat atau tidak "
        "berdasarkan data seperti kelas tiket, jenis kelamin, usia, dan tarif. "
        "Seluruh alur machine learning, dari eksplorasi data sampai penerapan model, "
        "bisa diikuti lewat menu di sebelah kiri."
    )

    st.markdown(
        '<div class="fakta-row">'
        '<div class="fakta"><b>10 April 1912</b><span>Berlayar dari Southampton menuju New York</span></div>'
        '<div class="fakta"><b>15 April 1912</b><span>Tenggelam setelah menabrak gunung es di Atlantik Utara</span></div>'
        '<div class="fakta"><b>1.500+ jiwa</b><span>Perkiraan korban meninggal dari seluruh penumpang dan awak</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    selamat = int((df["Survived"] == 1).sum())
    tidak = int((df["Survived"] == 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Penumpang", len(df))
    c2.metric("Jumlah Fitur Model", len(FITUR))
    c3.metric("Selamat", f"{selamat} ({selamat / len(df) * 100:.1f}%)")
    c4.metric("Tidak Selamat", f"{tidak} ({tidak / len(df) * 100:.1f}%)")

    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.subheader("Distribusi Keselamatan")
        dist = df["diagnosis"].value_counts().reset_index()
        dist.columns = ["Status", "Jumlah"]
        fig = px.pie(dist, names="Status", values="Jumlah",
                     color="Status", color_discrete_map=WARNA, hole=0.4)
        st.plotly_chart(fig, width="stretch")
    with kanan:
        st.subheader("Alur Aplikasi")
        st.markdown(
            """
1. **Tentang Dataset**: mengenal kolom dan kualitas data.
2. **Eksplorasi Data (EDA)**: mencari pola yang memengaruhi keselamatan.
3. **Preprocessing**: mengisi nilai kosong, encoding, scaling, dan split data.
4. **Reduksi Dimensi (PCA)**: meringkas fitur menjadi komponen utama.
5. **Teknik Optimasi (SVM)**: mencari parameter SVM terbaik dengan Grid/Random Search.
6. **Modelling & Evaluasi**: melatih dan membandingkan 5 algoritma.
7. **Prediksi Satu Penumpang** dan **Prediksi Massal (CSV)**: memakai model untuk data baru.
8. **Kesimpulan & Saran**: ringkasan temuan dan rekomendasi.
"""
        )

    st.info("Aplikasi ini dibuat untuk pembelajaran machine learning.")


# =========================
# 2. TENTANG DATASET
# =========================
def tentang_dataset():
    st.header("Tentang Dataset")
    st.write(
        "Dataset Titanic berisi data penumpang kapal yang tenggelam pada 15 April 1912 setelah "
        "menabrak gunung es. Setiap baris adalah satu penumpang dan kolom **Survived** "
        "menunjukkan apakah ia selamat."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Baris", raw.shape[0])
    c2.metric("Jumlah Kolom", raw.shape[1])
    c3.metric("Kolom Kosong", int((raw.isna().sum() > 0).sum()))

    st.subheader("Kamus Data")
    st.dataframe(KAMUS_DATA, width="stretch", hide_index=True)

    st.subheader("Cuplikan Data Asli")
    st.dataframe(raw.head(20), width="stretch")

    st.subheader("Tipe Data & Nilai Kosong")
    info = pd.DataFrame({
        "Tipe Data": raw.dtypes.astype(str),
        "Nilai Kosong": raw.isna().sum(),
        "Persen Kosong (%)": (raw.isna().mean() * 100).round(1),
        "Nilai Unik": raw.nunique(),
    })
    st.dataframe(info, width="stretch")

    st.subheader("Statistik Deskriptif")
    st.dataframe(raw[["Age", "SibSp", "Parch", "Fare"]].describe().transpose(), width="stretch")


# =========================
# 3. EKSPLORASI DATA (EDA)
# =========================
def eda():
    st.header("Eksplorasi Data (EDA)")

    def rate(mask):
        return df.loc[mask, "Survived"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selamat: Perempuan", f"{rate(df['Sex'] == 1):.1f}%")
    c2.metric("Selamat: Laki-laki", f"{rate(df['Sex'] == 0):.1f}%")
    c3.metric("Selamat: Kelas 1", f"{rate(df['Pclass'] == 1):.1f}%")
    c4.metric("Selamat: Kelas 3", f"{rate(df['Pclass'] == 3):.1f}%")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Tingkat Keselamatan", "Histogram", "Box Plot", "Scatter Plot", "Korelasi"]
    )

    with tab1:
        kat = st.selectbox(
            "Kelompokkan berdasarkan:",
            ["Kelas", "Jenis Kelamin", "Embarked", "SibSp", "Parch"], key="kat",
        )
        tabel = df.groupby(kat)["Survived"].agg(["mean", "count"]).reset_index()
        tabel["Persentase Selamat (%)"] = (tabel["mean"] * 100).round(1)
        fig = px.bar(tabel, x=kat, y="Persentase Selamat (%)", text="Persentase Selamat (%)",
                     hover_data={"count": True, "mean": False})
        fig.update_traces(marker_color="#1F4E79")
        st.plotly_chart(fig, width="stretch")

        st.write("Jumlah penumpang selamat dan tidak selamat per kelompok:")
        fig2 = px.histogram(df, x=kat, color="diagnosis", barmode="group",
                            color_discrete_map=WARNA)
        st.plotly_chart(fig2, width="stretch")

    with tab2:
        f = st.selectbox("Pilih fitur:", FITUR_NUM, index=1, key="hist")
        fig = px.histogram(df, x=f, color="diagnosis", barmode="overlay", opacity=0.7,
                           color_discrete_map=WARNA, nbins=30)
        st.plotly_chart(fig, width="stretch")

    with tab3:
        f = st.selectbox("Pilih fitur:", FITUR_NUM, index=1, key="box")
        fig = px.box(df, x="diagnosis", y=f, color="diagnosis", color_discrete_map=WARNA)
        st.plotly_chart(fig, width="stretch")

    with tab4:
        c1, c2 = st.columns(2)
        sx = c1.selectbox("Sumbu X:", FITUR_NUM, index=1, key="sx")
        sy = c2.selectbox("Sumbu Y:", FITUR_NUM, index=4, key="sy")
        fig = px.scatter(df, x=sx, y=sy, color="diagnosis",
                         color_discrete_map=WARNA, opacity=0.8)
        st.plotly_chart(fig, width="stretch")

    with tab5:
        st.write("Korelasi antar fitur dan target Survived (1 = selamat, 0 = tidak selamat).")
        korelasi = df[FITUR + ["Survived"]].corr().round(2)
        fig = px.imshow(korelasi, text_auto=True, aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(fig, width="stretch")


# =========================
# 4. PREPROCESSING
# =========================
def preprocessing():
    st.header("Preprocessing")
    st.write("Data mentah perlu dibersihkan dan diubah ke bentuk numerik sebelum dipakai model.")

    st.subheader("1. Menangani Nilai Kosong")
    sebelum = raw[["Age", "Fare", "Embarked", "Cabin"]].isna().sum()
    sesudah = pd.Series({
        "Age": int(df["Age"].isna().sum()),
        "Fare": int(df["Fare"].isna().sum()),
        "Embarked": int(df["Embarked"].isna().sum()),
        "Cabin": "dibuang",
    })
    st.dataframe(pd.DataFrame({"Sebelum": sebelum, "Sesudah": sesudah}), width="stretch")
    st.markdown(
        f"- **Age** diisi dengan median (**{STAT['age_med']:.1f}** tahun).\n"
        f"- **Embarked** diisi dengan modus (**{STAT['emb_mode']}**).\n"
        "- **Cabin** dibuang karena sebagian besar kosong."
    )

    st.subheader("2. Menghapus Kolom yang Tidak Dipakai")
    st.write("**PassengerId**, **Name**, **Ticket**, dan **Cabin** tidak dipakai karena berupa identitas atau terlalu banyak kosong.")

    st.subheader("3. Encoding Data Kategorikal")
    st.markdown(
        "- **Sex**: male → 0, female → 1.\n"
        "- **Embarked**: one-hot menjadi `Embarked_C`, `Embarked_Q`, `Embarked_S`."
    )
    contoh = pd.concat([raw[["Sex", "Embarked"]].head(6),
                        df[["Sex", "Embarked_C", "Embarked_Q", "Embarked_S"]].head(6)
                        .add_suffix(" (encoded)")], axis=1)
    st.dataframe(contoh, width="stretch")

    st.subheader("4. Standarisasi (StandardScaler)")
    st.write("Agar fitur dengan skala besar (seperti Fare) tidak mendominasi, semua fitur distandarkan ke rata-rata 0 dan simpangan baku 1.")
    f = st.selectbox("Lihat pengaruh pada fitur:", FITUR_NUM, index=4, key="scale_f")
    z = (df[f] - df[f].mean()) / df[f].std()
    k1, k2 = st.columns(2)
    k1.plotly_chart(px.histogram(df, x=f, nbins=30, title="Sebelum scaling"), width="stretch")
    k2.plotly_chart(px.histogram(x=z, nbins=30, title="Sesudah scaling",
                                 labels={"x": f}), width="stretch")

    st.subheader("5. Pembagian Data Latih dan Uji")
    Xtr, Xte, ytr, yte = bagi(FITUR)
    c1, c2 = st.columns(2)
    c1.metric("Data latih (80%)", len(Xtr))
    c2.metric("Data uji (20%)", len(Xte))
    komposisi = pd.DataFrame({
        "Data Latih (%)": (ytr.value_counts(normalize=True) * 100).round(1),
        "Data Uji (%)": (yte.value_counts(normalize=True) * 100).round(1),
    }).rename(index=LABEL)
    st.dataframe(komposisi, width="stretch")
    st.caption("Pembagian memakai stratifikasi sehingga proporsi selamat dan tidak selamat tetap seimbang.")

    st.success("Data siap dipakai: 9 fitur numerik, tanpa nilai kosong.")
    st.caption(
        "Catatan: nilai median/modus dihitung dari seluruh data. Untuk penelitian yang ketat, "
        "hitung dari data latih saja agar tidak ada kebocoran data."
    )
    st.dataframe(df[["diagnosis"] + FITUR].head(10), width="stretch")


# =========================
# 5. REDUKSI DIMENSI (PCA)
# =========================
def reduksi_pca():
    st.header("Reduksi Dimensi (PCA)")
    st.write(
        "PCA meringkas banyak fitur menjadi beberapa **komponen utama** yang menangkap "
        "variasi terbesar pada data."
    )

    Xs = StandardScaler().fit_transform(df[FITUR])
    pca = PCA(random_state=42).fit(Xs)
    var = pca.explained_variance_ratio_ * 100
    kum = var.cumsum()
    nama = [f"PC{i + 1}" for i in range(len(var))]

    n90 = int(np.argmax(kum >= 90)) + 1
    c1, c2, c3 = st.columns(3)
    c1.metric("Fitur Asli", len(FITUR))
    c2.metric("Komponen untuk ≥ 90% varians", n90)
    c3.metric("Varians PC1 + PC2", f"{kum[1]:.1f}%")

    st.subheader("Varians yang Dijelaskan")
    scree = pd.DataFrame({"Komponen": nama, "Varians (%)": var.round(2),
                          "Kumulatif (%)": kum.round(2)})
    fig = px.bar(scree, x="Komponen", y="Varians (%)")
    fig.add_scatter(x=scree["Komponen"], y=scree["Kumulatif (%)"],
                    mode="lines+markers", name="Kumulatif (%)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Proyeksi 2 Dimensi")
    proj = PCA(n_components=2, random_state=42).fit_transform(Xs)
    pdf = pd.DataFrame(proj, columns=["PC1", "PC2"])
    pdf["diagnosis"] = df["diagnosis"].values
    fig = px.scatter(pdf, x="PC1", y="PC2", color="diagnosis",
                     color_discrete_map=WARNA, opacity=0.7)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Kontribusi Fitur pada Komponen (Loadings)")
    n = st.slider("Jumlah komponen ditampilkan", 2, len(FITUR), 3, key="pca_n")
    load = pd.DataFrame(pca.components_[:n], index=nama[:n], columns=FITUR).round(2)
    fig = px.imshow(load, text_auto=True, aspect="auto",
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Pengaruh Jumlah Komponen terhadap Akurasi (SVM)")
    hasil = akurasi_per_komponen()
    fig = px.line(hasil, x="Jumlah Komponen", y="Akurasi CV", markers=True)
    st.plotly_chart(fig, width="stretch")
    terbaik = hasil.sort_values("Akurasi CV", ascending=False).iloc[0]
    st.info(
        f"Akurasi cross-validation tertinggi **{terbaik['Akurasi CV'] * 100:.2f}%** "
        f"dengan **{int(terbaik['Jumlah Komponen'])} komponen**. "
        "Pada Titanic, fiturnya hanya 9 sehingga PCA lebih berguna untuk visualisasi "
        "daripada untuk menaikkan akurasi. Opsi PCA juga tersedia di halaman Modelling & Evaluasi."
    )


# =========================
# 6. TEKNIK OPTIMASI (SVM)
# =========================
def optimasi_svm():
    st.header("Teknik Optimasi (SVM)")
    st.write(
        "Kinerja SVM sangat dipengaruhi hyperparameter **kernel**, **C**, dan **gamma**. "
        "Halaman ini mencari kombinasi terbaik dengan cross-validation pada data latih."
    )

    metode = st.radio("Metode pencarian:", ["Grid Search", "Random Search"], horizontal=True)
    c1, c2 = st.columns(2)
    kernel = c1.multiselect("Kernel:", ["rbf", "linear", "poly", "sigmoid"], default=["rbf", "linear"])
    C_list = c2.multiselect("Nilai C:", [0.01, 0.1, 1, 10, 100], default=[0.1, 1, 10, 100])
    gamma_list = c1.multiselect("Nilai gamma:", ["scale", 0.001, 0.01, 0.1, 1],
                                default=["scale", 0.01, 0.1, 1])
    cv_k = c2.slider("Jumlah fold CV", 3, 10, 5)
    scoring = c1.selectbox("Metrik penilaian:", ["accuracy", "f1", "roc_auc"])
    n_iter = c2.slider("Jumlah iterasi (Random Search)", 5, 50, 15) if metode == "Random Search" else None

    total = len(kernel) * len(C_list) * len(gamma_list)
    st.caption(f"Total kombinasi: {total}")

    if st.button("Jalankan Optimasi", type="primary"):
        if total == 0:
            st.warning("Pilih minimal satu nilai untuk kernel, C, dan gamma.")
        else:
            Xtr, Xte, ytr, yte = bagi(FITUR)
            pipe = make_pipeline(StandardScaler(), SVC(random_state=42))
            grid = {"svc__kernel": kernel, "svc__C": C_list, "svc__gamma": gamma_list}
            cv = StratifiedKFold(cv_k, shuffle=True, random_state=42)
            if metode == "Grid Search":
                cari = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=-1)
            else:
                cari = RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, total), cv=cv,
                                          scoring=scoring, random_state=42, n_jobs=-1)
            with st.spinner("Mencari parameter terbaik..."):
                cari.fit(Xtr, ytr)

            dasar = make_pipeline(StandardScaler(), SVC(random_state=42)).fit(Xtr, ytr)
            res = pd.DataFrame(cari.cv_results_)
            res = res.rename(columns={
                "param_svc__kernel": "kernel", "param_svc__C": "C",
                "param_svc__gamma": "gamma", "mean_test_score": "skor_cv",
            })
            res["gamma"] = res["gamma"].astype(str)
            res["C"] = res["C"].astype(str)
            top = res.sort_values("skor_cv", ascending=False)[["kernel", "C", "gamma", "skor_cv"]].head(10)

            peta = None
            rbf = res[res["kernel"] == "rbf"]
            if not rbf.empty:
                peta = rbf.pivot_table(index="C", columns="gamma", values="skor_cv", aggfunc="max")

            bp = cari.best_params_
            st.session_state["svm_best"] = {
                "kernel": bp["svc__kernel"], "C": bp["svc__C"], "gamma": bp["svc__gamma"],
            }
            st.session_state["opt_hasil"] = {
                "metode": metode, "scoring": scoring, "skor_cv": cari.best_score_,
                "acc_dasar": accuracy_score(yte, dasar.predict(Xte)),
                "acc_tuned": accuracy_score(yte, cari.best_estimator_.predict(Xte)),
                "top": top, "peta": peta,
            }

    hasil = st.session_state.get("opt_hasil")
    if hasil:
        bp = st.session_state["svm_best"]
        st.success(
            f"Parameter terbaik ({hasil['metode']}): kernel = **{bp['kernel']}**, "
            f"C = **{bp['C']}**, gamma = **{bp['gamma']}**"
        )
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Skor CV terbaik ({hasil['scoring']})", f"{hasil['skor_cv']:.4f}")
        m2.metric("Akurasi uji SVM default", f"{hasil['acc_dasar'] * 100:.2f}%")
        selisih = (hasil["acc_tuned"] - hasil["acc_dasar"]) * 100
        m3.metric("Akurasi uji SVM hasil optimasi", f"{hasil['acc_tuned'] * 100:.2f}%",
                  delta=f"{selisih:+.2f}%")

        st.subheader("10 Kombinasi Terbaik")
        st.dataframe(hasil["top"].round(4), width="stretch", hide_index=True)

        if hasil["peta"] is not None:
            st.subheader("Peta Skor CV untuk Kernel RBF (C vs gamma)")
            fig = px.imshow(hasil["peta"].round(3), text_auto=True, aspect="auto",
                            color_continuous_scale="Blues", labels={"color": "Skor CV"})
            st.plotly_chart(fig, width="stretch")

        st.info(f"Model **{NAMA_TUNED}** sekarang tersedia di halaman Modelling & Evaluasi dan Prediksi.")
    else:
        st.caption("Belum ada hasil. Atur parameter lalu klik Jalankan Optimasi.")


# =========================
# 7. MODELLING & EVALUASI
# =========================
def modelling():
    st.header("Modelling & Evaluasi")

    fitur = st.multiselect("Pilih fitur untuk pemodelan:", FITUR, default=FITUR)
    algo, param = pilih_algoritma("model")

    pakai_pca = st.checkbox("Gunakan PCA sebelum model")
    pca_n = None
    if pakai_pca and len(fitur) >= 2:
        pca_n = st.slider("Jumlah komponen PCA", 1, len(fitur), min(3, len(fitur)))

    if len(fitur) < 2:
        st.warning("Pilih minimal 2 fitur sebelum menjalankan model.")
        return

    if st.button("Jalankan Model", type="primary"):
        model, Xte, yte = latih(fitur, algo, param, pca_n)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        skor_cv = cross_val_score(buat_model(algo, param, pca_n), df[fitur], df["Survived"], cv=cv)

        st.success(f"Akurasi data uji: {accuracy_score(yte, pred) * 100:.2f}%")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Precision", f"{precision_score(yte, pred):.3f}")
        c2.metric("Recall", f"{recall_score(yte, pred):.3f}")
        c3.metric("F1-score", f"{f1_score(yte, pred):.3f}")
        c4.metric("ROC AUC", f"{roc_auc_score(yte, proba):.3f}")
        c5.metric("Akurasi CV (5-fold)", f"{skor_cv.mean() * 100:.2f}%",
                  help=f"Simpangan baku: {skor_cv.std() * 100:.2f}%")
        st.caption("Metrik dihitung dengan kelas positif = Selamat.")

        kiri, kanan = st.columns(2)
        with kiri:
            st.subheader("Confusion Matrix")
            cm = pd.DataFrame(
                confusion_matrix(yte, pred, labels=[0, 1]),
                index=["Aktual Tidak Selamat", "Aktual Selamat"],
                columns=["Prediksi Tidak Selamat", "Prediksi Selamat"],
            )
            st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues"),
                            width="stretch")
        with kanan:
            st.subheader("Kurva ROC")
            fpr, tpr, _ = roc_curve(yte, proba)
            fig = px.line(x=fpr, y=tpr, labels={"x": "False Positive Rate", "y": "True Positive Rate"})
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
            st.plotly_chart(fig, width="stretch")

        clf = model[-1]
        if hasattr(clf, "feature_importances_"):
            nilai = clf.feature_importances_
        elif hasattr(clf, "coef_"):
            nilai = abs(clf.coef_[0])
        else:
            nilai = None

        if nilai is not None:
            st.subheader("Fitur Paling Berpengaruh")
            index = [f"PC{i + 1}" for i in range(len(nilai))] if pca_n else fitur
            imp = pd.Series(nilai, index=index).sort_values().tail(10)
            fig = px.bar(imp, orientation="h", labels={"value": "Pentingnya fitur", "index": "Fitur"})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader("Perbandingan Semua Algoritma")
    st.caption("Parameter default, fitur sesuai pilihan di atas, tanpa PCA.")
    if st.button("Bandingkan 5 Algoritma"):
        with st.spinner("Melatih semua model..."):
            hasil = bandingkan(tuple(fitur))
        tampil = hasil.set_index("Algoritma")
        st.dataframe(tampil.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8cf"),
                     width="stretch")
        panjang = hasil.melt(id_vars="Algoritma",
                             value_vars=["Akurasi Uji", "F1-score", "ROC AUC"],
                             var_name="Metrik", value_name="Nilai")
        fig = px.bar(panjang, x="Algoritma", y="Nilai", color="Metrik", barmode="group")
        st.plotly_chart(fig, width="stretch")


# =========================
# 8. PREDIKSI SATU PENUMPANG
# =========================
def prediksi_satu():
    st.header("Prediksi Satu Penumpang")
    st.write("Masukkan data penumpang, lalu jalankan prediksi.")

    algo, param = pilih_algoritma("pred")

    st.subheader("Input Data Penumpang")
    kiri, kanan = st.columns(2)
    pclass = kiri.selectbox("Kelas tiket (Pclass):", [1, 2, 3], index=2)
    sex_txt = kanan.selectbox("Jenis kelamin:", ["Laki-laki", "Perempuan"])
    umur = kiri.slider("Usia (Age)", 0.0, 80.0, float(STAT["age_med"]), step=1.0)
    fare = kanan.slider("Tarif (Fare)", 0.0, float(df["Fare"].max()), float(STAT["fare_med"]), step=0.5)
    sibsp = kiri.slider("Saudara / pasangan di kapal (SibSp)", 0, 8, 0)
    parch = kanan.slider("Orang tua / anak di kapal (Parch)", 0, 6, 0)
    pelabuhan = st.selectbox(
        "Pelabuhan naik (Embarked):", list(PELABUHAN),
        format_func=lambda k: f"{k} - {PELABUHAN[k]}",
    )

    if st.button("Prediksi", type="primary"):
        model, Xte, yte = latih(FITUR, algo, param)
        akurasi = accuracy_score(yte, model.predict(Xte))

        data_input = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": 1 if sex_txt == "Perempuan" else 0,
            "Age": umur, "SibSp": sibsp, "Parch": parch, "Fare": fare,
            "Embarked_C": int(pelabuhan == "C"),
            "Embarked_Q": int(pelabuhan == "Q"),
            "Embarked_S": int(pelabuhan == "S"),
        }])[FITUR]

        kelas = int(model.predict(data_input)[0])
        proba = model.predict_proba(data_input)[0]

        if kelas == 1:
            st.success("Hasil prediksi: **SELAMAT**")
        else:
            st.error("Hasil prediksi: **TIDAK SELAMAT**")

        c1, c2 = st.columns(2)
        c1.metric("Probabilitas Selamat", f"{proba[1] * 100:.1f}%")
        c2.metric("Probabilitas Tidak Selamat", f"{proba[0] * 100:.1f}%")
        st.progress(float(proba[1]), text="Peluang selamat")
        st.caption(f"Akurasi model pada data uji: {akurasi * 100:.2f}%")
        st.warning("Hasil ini hanya perkiraan statistik untuk pembelajaran.")


# =========================
# 9. PREDIKSI MASSAL (CSV)
# =========================
def prediksi_massal():
    st.header("Prediksi Massal (CSV)")
    st.write(
        "Unggah file CSV berisi banyak penumpang untuk diprediksi sekaligus. "
        f"Kolom wajib: `{', '.join(KOLOM_WAJIB)}`. Kolom lain (misalnya Name atau PassengerId) boleh ada."
    )

    contoh = raw[["PassengerId", "Name"] + KOLOM_WAJIB].head(10)
    st.download_button("Unduh template contoh (CSV)", contoh.to_csv(index=False).encode("utf-8"),
                       file_name="template_penumpang.csv", mime="text/csv")

    algo, param = pilih_algoritma("massal")
    file = st.file_uploader("Unggah file CSV", type=["csv"])

    if file is not None and st.button("Prediksi Semua", type="primary"):
        try:
            data = pd.read_csv(file)
            hilang = [k for k in KOLOM_WAJIB if k not in data.columns]
            if hilang:
                raise ValueError(f"Kolom berikut tidak ditemukan: {', '.join(hilang)}")
            olahan = olah(data, STAT["age_med"], STAT["fare_med"], STAT["emb_mode"])
        except Exception as e:
            st.error(f"Gagal memproses file: {e}")
            st.session_state.pop("massal_hasil", None)
        else:
            model, _, _ = latih(FITUR, algo, param)
            proba = model.predict_proba(olahan[FITUR])[:, 1]
            hasil = data.copy()
            hasil["Prediksi"] = np.where(proba >= 0.5, LABEL[1], LABEL[0])
            hasil["Probabilitas_Selamat (%)"] = (proba * 100).round(1)
            st.session_state["massal_hasil"] = hasil

    hasil = st.session_state.get("massal_hasil")
    if hasil is not None:
        st.subheader("Hasil Prediksi")
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Penumpang", len(hasil))
        c2.metric("Prediksi Selamat", int((hasil["Prediksi"] == LABEL[1]).sum()))
        c3.metric("Prediksi Tidak Selamat", int((hasil["Prediksi"] == LABEL[0]).sum()))

        st.dataframe(hasil, width="stretch", height=350)

        kiri, kanan = st.columns(2)
        dist = hasil["Prediksi"].value_counts().reset_index()
        dist.columns = ["Status", "Jumlah"]
        kiri.plotly_chart(px.pie(dist, names="Status", values="Jumlah", color="Status",
                                 color_discrete_map=WARNA, hole=0.4), width="stretch")
        kanan.plotly_chart(px.histogram(hasil, x="Probabilitas_Selamat (%)", nbins=20),
                           width="stretch")

        if "Survived" in hasil.columns:
            aktual = pd.to_numeric(hasil["Survived"], errors="coerce")
            ada = aktual.notna()
            if ada.any():
                pred = (hasil["Prediksi"] == LABEL[1]).astype(int)
                st.success(
                    "Kolom Survived ditemukan. Akurasi terhadap data aktual: "
                    f"{accuracy_score(aktual[ada].astype(int), pred[ada]) * 100:.2f}%"
                )

        st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_prediksi_titanic.csv", mime="text/csv")


# =========================
# 10. KESIMPULAN & SARAN
# =========================
def kesimpulan():
    st.header("Kesimpulan & Saran")

    with st.spinner("Menghitung ringkasan model..."):
        hasil = bandingkan(tuple(FITUR))
    terbaik = hasil.sort_values("Akurasi CV (5-fold)", ascending=False).iloc[0]

    def rate(mask):
        return df.loc[mask, "Survived"].mean() * 100

    perempuan, laki = rate(df["Sex"] == 1), rate(df["Sex"] == 0)
    k1, k3 = rate(df["Pclass"] == 1), rate(df["Pclass"] == 3)
    anak = rate(df["Age"] <= 12)

    st.subheader("Kesimpulan")
    st.markdown(
        f"""
- Dari **{len(df)} penumpang**, sebanyak **{df['Survived'].mean() * 100:.1f}%** selamat.
- **Jenis kelamin** adalah faktor terkuat: penumpang perempuan selamat **{perempuan:.1f}%**, laki-laki hanya **{laki:.1f}%**.
- **Kelas tiket** berpengaruh besar: kelas 1 selamat **{k1:.1f}%**, kelas 3 hanya **{k3:.1f}%**.
- Anak-anak (usia ≤ 12 tahun) selamat **{anak:.1f}%**, lebih tinggi dari rata-rata keseluruhan.
- Dari 5 algoritma yang dibandingkan, **{terbaik['Algoritma']}** memberi akurasi cross-validation tertinggi, yaitu **{terbaik['Akurasi CV (5-fold)'] * 100:.2f}%** (akurasi data uji {terbaik['Akurasi Uji'] * 100:.2f}%).
- PCA tidak banyak menaikkan akurasi karena jumlah fitur sedikit. Optimasi SVM bisa membantu, tetapi kenaikannya biasanya kecil.
"""
    )

    st.subheader("Perbandingan Model")
    st.dataframe(hasil.set_index("Algoritma").style.format("{:.3f}"), width="stretch")

    if "opt_hasil" in st.session_state:
        o = st.session_state["opt_hasil"]
        st.caption(
            f"SVM hasil optimasi: akurasi uji {o['acc_tuned'] * 100:.2f}% "
            f"(SVM default {o['acc_dasar'] * 100:.2f}%)."
        )

    st.subheader("Saran")
    st.markdown(
        """
1. **Tambah fitur baru**: ambil gelar dari kolom Name (Mr, Mrs, Miss, Master), buat `FamilySize = SibSp + Parch + 1`, dan ambil huruf dek dari Cabin.
2. **Isi usia yang kosong lebih cerdas**, misalnya median per gelar atau per kelas, bukan satu median untuk semua.
3. **Hitung median/modus dari data latih saja** agar evaluasi bebas kebocoran data.
4. **Coba model lain** seperti Gradient Boosting atau XGBoost, dan gabungkan beberapa model (ensemble).
5. **Gunakan cross-validation** saat membandingkan model karena data uji hanya sekitar 180 baris, sehingga hasilnya mudah berubah.
"""
    )

    st.subheader("Keterbatasan")
    st.warning(
        "Dataset hanya memuat 891 penumpang dan fitur yang tersedia terbatas. "
        "Model menangkap pola historis, bukan sebab-akibat, dan aplikasi ini hanya untuk pembelajaran."
    )


# =========================
# NAVIGASI
# =========================
halaman = st.navigation({
    "": [
        st.Page(beranda, title="Beranda", icon=":material/home:", default=True),
        st.Page(tentang_dataset, title="Tentang Dataset", icon=":material/database:"),
        st.Page(eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page(preprocessing, title="Preprocessing", icon=":material/tune:"),
        st.Page(reduksi_pca, title="Reduksi Dimensi (PCA)", icon=":material/bubble_chart:"),
        st.Page(optimasi_svm, title="Teknik Optimasi (SVM)", icon=":material/auto_fix_high:"),
        st.Page(modelling, title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page(prediksi_satu, title="Prediksi Satu Penumpang", icon=":material/person_search:"),
        st.Page(prediksi_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page(kesimpulan, title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
})

terapkan_tema()
banner()

halaman.run()

st.sidebar.markdown("---")
st.sidebar.caption("Proyek Machine Learning - Klasifikasi Titanic")
