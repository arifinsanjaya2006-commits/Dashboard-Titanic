import io
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
    cross_val_score, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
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

# >>> ISI DATA KELOMPOK KAMU DI SINI <<<
KELOMPOK = {
    "Nama Kelompok": "Kelompok 9",
    "Dosen Pembimbing": "FARIZI ILHAM S.Kom., M.Kom.",
}
ANGGOTA = [
    {"Nama": "Arifin Sanjaya", "NIM": "241011400512", "Kelas": "05TPLP013", "Email": "arifinsanjaya2006@gmail.com"},
    {"Nama": "Ferdi Handika Arya Pratama ", "NIM": "241011400539", "Kelas": "05TPLP013", "Email": "ferdihanss836@gmail.com"},
    {"Nama": "Zaltan Ibrahim", "NIM": "241011401573", "Kelas": "05TPLP013", "Email": "zaltamibrahim@gmail.com"},
]

NAMA_CSV = "train 2.csv"
LOKASI_CSV = [Path(__file__).resolve().parent / NAMA_CSV, Path.cwd() / NAMA_CSV]

LABEL = {0: "Tidak Selamat", 1: "Selamat"}
WARNA = {"Tidak Selamat": "#B3261E", "Selamat": "#1F4E79"}
PELABUHAN = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}

ALGORITMA = ["Logistic Regression", "KNN", "SVM", "Decision Tree", "Random Forest"]
PARAM_DEFAULT = {
    "Logistic Regression": 1.0, "KNN": 5, "SVM": 1.0,
    "Decision Tree": 4, "Random Forest": 100,
}
NAMA_TUNED = "SVM (Hasil Optimasi)"

# Dua teknik scaling yang dibandingkan
SCALER = {
    "Standarisasi (StandardScaler)": StandardScaler,
    "Normalisasi (MinMaxScaler)": MinMaxScaler,
}
SCALER_DEFAULT = "Standarisasi (StandardScaler)"

# Kabin: huruf pertama = dek. A/T = dek teratas, G = paling bawah, 0 = tidak diketahui
DECK_MAP = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "T": 1}
DECK_LABEL = {0: "Tidak diketahui", 1: "A/T", 2: "B", 3: "C", 4: "D", 5: "E", 6: "F", 7: "G"}

FITUR = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Has_Cabin", "Deck",
    "Embarked_C", "Embarked_Q", "Embarked_S",
]
FITUR_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
KOLOM_WAJIB = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
N_PCA = 7

NAMA_FITUR = {
    "Pclass": "Kelas tiket", "Sex": "Jenis kelamin", "Age": "Usia", "SibSp": "Saudara/pasangan",
    "Parch": "Orang tua/anak", "Fare": "Tarif tiket", "Has_Cabin": "Punya data kabin",
    "Deck": "Letak dek kabin", "Embarked_C": "Naik di Cherbourg",
    "Embarked_Q": "Naik di Queenstown", "Embarked_S": "Naik di Southampton",
}

KAMUS_DATA = pd.DataFrame(
    [
        ("PassengerId", "ID unik penumpang", "Tidak dipakai (hanya identitas)"),
        ("Survived", "Status keselamatan (0 = tidak selamat, 1 = selamat)", "Target"),
        ("Pclass", "Kelas tiket (1 = atas, 2 = menengah, 3 = bawah)", "Fitur"),
        ("Name", "Nama penumpang", "Tidak dipakai"),
        ("Sex", "Jenis kelamin (male / female)", "Fitur (di-encode)"),
        ("Age", "Usia dalam tahun", "Fitur (kosong diisi Median Imputer)"),
        ("SibSp", "Jumlah saudara / pasangan di kapal", "Fitur"),
        ("Parch", "Jumlah orang tua / anak di kapal", "Fitur"),
        ("Ticket", "Nomor tiket", "Tidak dipakai"),
        ("Fare", "Tarif tiket", "Fitur"),
        ("Cabin", "Nomor kabin", "Fitur turunan: Has_Cabin dan Deck"),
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
.banner .teks{display:flex;flex-direction:column;gap:.3rem;}
.banner .judul{font-family:Georgia,'Times New Roman',serif;font-size:1.65rem;font-weight:700;line-height:1.25;color:var(--navy);margin:0;padding:0;}
.banner .sub{margin:0;padding:0;line-height:1.4;color:var(--muted);font-size:.92rem;}
.banner svg{flex:0 0 auto;width:330px;max-width:38%;height:auto;}
@media (max-width:760px){.banner{flex-direction:column;align-items:flex-start;}.banner svg{max-width:100%;width:100%;}}

/* Kartu fakta */
.fakta-row{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin:.4rem 0 1.2rem 0;}
.fakta{background:#F6F9FC;border:1px solid var(--line);border-top:3px solid var(--gold);border-radius:12px;padding:.9rem 1rem;}
.fakta b{display:block;color:var(--navy);font-family:Georgia,'Times New Roman',serif;font-size:1.15rem;}
.fakta span{color:var(--muted);font-size:.88rem;}
@media (max-width:760px){.fakta-row{grid-template-columns:1fr;}}
/* Kartu algoritma terbaik */
.terbaik{display:flex;align-items:center;gap:1.2rem;background:linear-gradient(120deg,#FFFFFF 0%,#FBF6E4 100%);
  border:1px solid #E8D9A0;border-left:6px solid var(--gold);border-radius:14px;padding:1rem 1.4rem;margin:.4rem 0 1.2rem 0;
  box-shadow:0 3px 12px rgba(201,162,39,.15);}
.terbaik .ikon{font-size:2.4rem;}
.terbaik .label{font-size:.75rem;letter-spacing:.18em;color:var(--muted);font-weight:700;text-transform:uppercase;}
.terbaik .nama{font-family:Georgia,'Times New Roman',serif;font-size:1.7rem;font-weight:700;color:var(--navy);line-height:1.2;}
.terbaik .detail{color:var(--muted);font-size:.9rem;margin-top:.2rem;}

/* Kartu identitas */
.identitas{background:#FFFFFF;border:1px solid var(--line);border-top:4px solid var(--navy);border-radius:12px;
  padding:.9rem 1.2rem;margin:.2rem 0 1.2rem 0;box-shadow:0 2px 8px rgba(11,37,69,.06);}
.identitas .judul{font-family:Georgia,'Times New Roman',serif;font-weight:700;color:var(--navy);margin-bottom:.4rem;}
.identitas table{border-collapse:collapse;font-size:.92rem;}
.identitas td{padding:.12rem .6rem .12rem 0;color:#10243E;vertical-align:top;}
.identitas td:first-child{color:var(--muted);min-width:130px;}
.side-id{font-size:.8rem;color:var(--muted);line-height:1.5;}
.side-id b{color:var(--navy);}
/* Bagian Titanic untuk pemula */
.fakta-row.empat{grid-template-columns:repeat(4,1fr);}
@media (max-width:980px){.fakta-row.empat{grid-template-columns:repeat(2,1fr);}}
@media (max-width:560px){.fakta-row.empat{grid-template-columns:1fr;}}
.fakta .angka{display:block;color:var(--navy);font-family:Georgia,'Times New Roman',serif;font-size:1.45rem;font-weight:700;}
.linimasa{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:.6rem 0 1.2rem 0;position:relative;}
.linimasa .langkah{position:relative;padding-top:1.1rem;border-top:3px solid var(--line);}
.linimasa .langkah::before{content:"";position:absolute;top:-8px;left:0;width:13px;height:13px;border-radius:50%;background:var(--navy);border:2px solid #FFFFFF;box-shadow:0 0 0 2px var(--navy);}
.linimasa .langkah.akhir::before{background:var(--gold);box-shadow:0 0 0 2px var(--gold);}
.linimasa .tgl{font-weight:700;color:var(--navy);font-size:.92rem;}
.linimasa .ket{color:#2A3F5F;font-size:.88rem;line-height:1.45;margin-top:.15rem;}
@media (max-width:860px){.linimasa{grid-template-columns:1fr 1fr;}}
@media (max-width:560px){.linimasa{grid-template-columns:1fr;}}
.kotak-row{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin:.4rem 0 1rem 0;}
@media (max-width:760px){.kotak-row{grid-template-columns:1fr;}}
.kotak{background:#F6F9FC;border:1px solid var(--line);border-left:4px solid var(--blue);border-radius:12px;padding:.9rem 1.1rem;}
.kotak .t{display:block;color:var(--navy);font-family:Georgia,'Times New Roman',serif;font-weight:700;font-size:1.05rem;margin-bottom:.25rem;}
.kotak span b{color:var(--navy);}
.kotak span{color:#2A3F5F;font-size:.92rem;line-height:1.55;}

/* Tim penyusun */
.tim{background:#FFFFFF;border:1px solid var(--line);border-top:4px solid var(--navy);border-radius:14px;padding:1rem 1.3rem 1.1rem 1.3rem;margin:.4rem 0 1.4rem 0;box-shadow:0 2px 8px rgba(11,37,69,.06);}
.tim .judul{font-family:Georgia,'Times New Roman',serif;font-weight:700;font-size:1.15rem;color:var(--navy);margin-bottom:.7rem;}
.tim-row{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;}
@media (max-width:860px){.tim-row{grid-template-columns:1fr;}}
.anggota{background:linear-gradient(160deg,#FFFFFF 0%,#F3F7FB 100%);border:1px solid var(--line);border-radius:12px;padding:.9rem 1rem;text-align:center;}
.anggota .avatar{width:54px;height:54px;border-radius:50%;background:var(--navy);color:#FFFFFF;display:flex;align-items:center;justify-content:center;margin:0 auto .5rem auto;font-family:Georgia,'Times New Roman',serif;font-weight:700;font-size:1.2rem;border:3px solid var(--gold);}
.anggota .nama{font-weight:700;color:var(--navy);font-size:1rem;}
.anggota .info{color:var(--muted);font-size:.85rem;line-height:1.55;margin-top:.2rem;word-break:break-word;}
.tim .dospem{margin-top:.8rem;padding-top:.7rem;border-top:1px dashed var(--line);color:var(--muted);font-size:.92rem;}
.tim .dospem b{color:var(--navy);}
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
        '<div class="banner"><div class="teks">'
        '<div class="brand">RMS TITANIC · 1912</div>'
        '<div class="judul">Sistem Klasifikasi Keselamatan Penumpang</div>'
        '<div class="sub">Prediksi penumpang selamat atau tidak dengan Machine Learning</div>'
        f'</div>{KAPAL_SVG}</div>',
        unsafe_allow_html=True,
    )


# =========================
# DATA
# =========================
def olah(raw, emb_mode):
    """Encoding dan fitur kabin.

    Age dan Fare yang kosong sengaja dibiarkan: keduanya diisi oleh Median Imputer
    di dalam pipeline, yang hanya belajar dari data latih (tanpa kebocoran data).
    """
    d = raw.copy()
    d["Age"] = pd.to_numeric(d["Age"], errors="coerce")
    d["Fare"] = pd.to_numeric(d["Fare"], errors="coerce")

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

    # Cabin tidak dibuang: diubah menjadi Has_Cabin (ada/tidaknya data kabin) dan Deck (letak dek)
    if "Cabin" in d.columns:
        cab = d["Cabin"].astype("string").str.strip().replace("", pd.NA)
    else:
        cab = pd.Series(pd.NA, index=d.index, dtype="string")
    d["Has_Cabin"] = cab.notna().astype(int)
    d["Deck"] = cab.str[0].str.upper().map(DECK_MAP).fillna(0).astype(int)

    for p in PELABUHAN:
        d[f"Embarked_{p}"] = (d["Embarked"] == p).astype(int)
    return d


def sumber_data():
    """Cari train_2.csv di folder main.py dan folder kerja. Jika tidak ada, minta unggah."""
    for lokasi in LOKASI_CSV:
        if lokasi.exists():
            return lokasi
    st.error(
        f"File **{NAMA_CSV}** tidak ditemukan. Letakkan di folder yang sama dengan main.py:\n\n"
        f"`{LOKASI_CSV[0].parent}`\n\natau unggah file tersebut di bawah ini."
    )
    unggah = st.file_uploader(f"Unggah {NAMA_CSV}", type=["csv"])
    if unggah is None:
        st.stop()
    return unggah.getvalue()


@st.cache_data
def load_data(sumber):
    raw = pd.read_csv(io.BytesIO(sumber) if isinstance(sumber, bytes) else sumber)
    stat = {
        "age_med": float(raw["Age"].median()),
        "fare_med": float(raw["Fare"].median()),
        "emb_mode": raw["Embarked"].mode()[0],
    }
    d = olah(raw, stat["emb_mode"])
    d["diagnosis"] = d["Survived"].map(LABEL)
    d["Kelas"] = d["Pclass"].map({1: "Kelas 1", 2: "Kelas 2", 3: "Kelas 3"})
    d["Jenis Kelamin"] = d["Sex"].map({0: "Laki-laki", 1: "Perempuan"})
    d["Kabin"] = d["Has_Cabin"].map({1: "Punya data kabin", 0: "Tanpa data kabin"})
    d["Dek"] = d["Deck"].map(DECK_LABEL)
    return raw, d, stat


raw, df, STAT = load_data(sumber_data())


# =========================
# MODEL
# =========================
def scaler_aktif():
    return st.session_state.get("scaler_pilihan", SCALER_DEFAULT)


def pilih_scaler(prefix):
    """Pilih teknik scaling; pilihan dipakai oleh semua halaman model dan prediksi."""
    opsi = list(SCALER)
    pilihan = st.selectbox(
        "Teknik scaling yang dipakai model:", opsi,
        index=opsi.index(scaler_aktif()), key=f"{prefix}_scaler",
    )
    st.session_state["scaler_pilihan"] = pilihan
    return pilihan


def langkah_dasar(scaler=None):
    """Median Imputer lalu scaling, selalu dipasang di awal pipeline."""
    return [SimpleImputer(strategy="median"), SCALER[scaler or scaler_aktif()]()]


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


def buat_model(algo, param, pca_n=None, scaler=None):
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

    langkah = langkah_dasar(scaler)
    if pca_n:
        langkah.append(PCA(n_components=pca_n, random_state=42))
    langkah.append(clf)
    return make_pipeline(*langkah)


def bagi(fitur):
    X, y = df[list(fitur)], df["Survived"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def latih(fitur, algo, param, pca_n=None, scaler=None):
    Xtr, Xte, ytr, yte = bagi(fitur)
    model = buat_model(algo, param, pca_n, scaler)
    model.fit(Xtr, ytr)
    return model, Xte, yte


@st.cache_data(show_spinner=False)
def bandingkan(fitur, scaler):
    """Bandingkan 5 algoritma (parameter default) pada fitur dan scaling yang sama."""
    fitur = list(fitur)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    baris = []
    for algo, param in PARAM_DEFAULT.items():
        model, Xte, yte = latih(fitur, algo, param, scaler=scaler)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        skor_cv = cross_val_score(buat_model(algo, param, scaler=scaler),
                                  df[fitur], df["Survived"], cv=cv)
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
def bandingkan_scaler():
    """Uji kestabilan dua teknik scaling: 5-fold diulang 3 kali, lalu lihat rata-rata dan simpangan baku."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    baris = []
    for nama in SCALER:
        for algo in ["Logistic Regression", "KNN", "SVM"]:
            skor = cross_val_score(buat_model(algo, PARAM_DEFAULT[algo], scaler=nama),
                                   df[FITUR], df["Survived"], cv=cv)
            baris.append({"Scaling": nama, "Algoritma": algo,
                          "Rata-rata": skor.mean(), "Std": skor.std()})
    return pd.DataFrame(baris)


@st.cache_data(show_spinner=False)
def fitur_berpengaruh():
    """Peringkat fitur dengan permutation importance.

    Untuk tiap lipatan 5-fold, Random Forest dilatih lalu satu fitur diacak pada data uji;
    semakin besar penurunan akurasi, semakin berpengaruh fitur tersebut.
    """
    X, y = df[FITUR], df["Survived"]
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    total = np.zeros(len(FITUR))
    for tr, te in cv.split(X, y):
        model = buat_model("Random Forest", 100, scaler=SCALER_DEFAULT).fit(X.iloc[tr], y.iloc[tr])
        hasil = permutation_importance(model, X.iloc[te], y.iloc[te], n_repeats=10,
                                       random_state=42, scoring="accuracy")
        total += hasil.importances_mean / 5
    kor = df[FITUR + ["Survived"]].corr()["Survived"].drop("Survived")
    tabel = pd.DataFrame({
        "Fitur": FITUR,
        "Pentingnya (%)": np.clip(total * 100, 0, None),
        "Korelasi dengan Survived": kor.reindex(FITUR).values,
    })
    return tabel.sort_values("Pentingnya (%)", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def analisis_pca():
    """PCA pada seluruh fitur (Median Imputer + StandardScaler). Mengembalikan varians, komponen, skor."""
    X = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(df[FITUR])
    pca = PCA(random_state=42).fit(X)
    return pca.explained_variance_ratio_, pca.components_, pca.transform(X)


@st.cache_data(show_spinner=False)
def tabel_komponen():
    """Ringkasan tiap komponen: varians, hubungan dengan target, dan kemampuan memprediksi sendirian."""
    var, comps, skor = analisis_pca()
    y = df["Survived"].values
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    baris = []
    for i in range(len(var)):
        kor = np.corrcoef(skor[:, i], y)[0, 1]
        acc = cross_val_score(LogisticRegression(), skor[:, [i]], y, cv=cv).mean()
        idx = np.argsort(-np.abs(comps[i]))[:3]
        dom = ", ".join(f"{FITUR[j]} ({comps[i][j]:+.2f})" for j in idx)
        baris.append({
            "Komponen": f"PC{i + 1}",
            "Varians (%)": var[i] * 100,
            "Kumulatif (%)": var[:i + 1].sum() * 100,
            "|Korelasi| dengan Survived": abs(kor),
            "Akurasi 1 Komponen": acc,
            "Fitur Dominan": dom,
        })
    return pd.DataFrame(baris)


@st.cache_data(show_spinner=False)
def akurasi_per_komponen():
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    baris = []
    for k in range(1, len(FITUR) + 1):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          PCA(n_components=k, random_state=42), SVC(random_state=42))
        baris.append({"Jumlah Komponen": k,
                      "Akurasi CV": cross_val_score(m, df[FITUR], df["Survived"], cv=cv).mean()})
    dasar = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(random_state=42))
    return pd.DataFrame(baris), cross_val_score(dasar, df[FITUR], df["Survived"], cv=cv).mean()


def tafsir_fitur(f, k):
    khusus = {
        "Sex": "Perempuan (kode 1) jauh lebih banyak yang selamat daripada laki-laki.",
        "Pclass": "Kelas tiket makin rendah (angka makin besar), peluang selamat makin kecil.",
        "Has_Cabin": "Penumpang yang tercatat punya kabin lebih sering selamat.",
        "Fare": "Tarif tiket makin mahal, peluang selamat cenderung naik.",
    }
    if f in khusus:
        return khusus[f]
    if abs(k) < 0.1:
        return "Hubungan linear dengan keselamatan lemah, pengaruhnya bisa bersifat non-linear."
    arah = "naik" if k > 0 else "turun"
    return f"Nilai makin besar, peluang selamat cenderung {arah}."


def kartu_tim():
    """Kartu tim penyusun (3 anggota) beserta dosen pembimbing."""
    kartu = ""
    for a in ANGGOTA:
        inisial = "".join(w[0] for w in a["Nama"].split()[:2]).upper()
        kartu += (
            '<div class="anggota">'
            f'<div class="avatar">{escape(inisial)}</div>'
            f'<div class="nama">{escape(a["Nama"])}</div>'
            f'<div class="info">NIM {escape(a["NIM"])}<br>{escape(a["Kelas"])}<br>{escape(a["Email"])}</div>'
            '</div>'
        )
    st.markdown(
        '<div class="tim">'
        f'<div class="judul">Tim Penyusun · {escape(KELOMPOK["Nama Kelompok"])}</div>'
        f'<div class="tim-row">{kartu}</div>'
        f'<div class="dospem">Dosen Pembimbing: <b>{escape(KELOMPOK["Dosen Pembimbing"])}</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def bagian_titanic():
    """Penjelasan tentang kapal Titanic untuk pembaca yang belum mengenalnya."""
    st.subheader("Mengenal RMS Titanic")
    st.write(
        "**RMS Titanic** adalah kapal penumpang raksasa milik perusahaan pelayaran White Star Line yang dibangun "
        "di kota Belfast, Irlandia Utara. Pada masanya, kapal ini termasuk yang terbesar dan termewah di dunia, "
        "dan sering disebut sebagai kapal yang \"tidak bisa tenggelam\". Dalam pelayaran perdananya dari "
        "Southampton (Inggris) menuju New York (Amerika Serikat) pada April 1912, Titanic menabrak gunung es "
        "di Samudra Atlantik Utara dan tenggelam kurang dari tiga jam kemudian."
    )

    st.markdown(
        '<div class="fakta-row empat">'
        '<div class="fakta"><span class="angka">269 m</span><span>Panjang kapal, sekitar 2,5 kali lapangan sepak bola</span></div>'
        '<div class="fakta"><span class="angka">±2.224</span><span>Jumlah penumpang dan awak yang ada di kapal</span></div>'
        '<div class="fakta"><span class="angka">20 sekoci</span><span>Hanya cukup untuk sekitar separuh orang di kapal</span></div>'
        '<div class="fakta"><span class="angka">1.500+</span><span>Perkiraan korban meninggal, sekitar 710 orang selamat</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**Kronologi singkat**")
    st.markdown(
        '<div class="linimasa">'
        '<div class="langkah"><div class="tgl">10 April 1912</div>'
        '<div class="ket">Berlayar dari Southampton, lalu singgah di Cherbourg (Prancis) dan Queenstown (Irlandia).</div></div>'
        '<div class="langkah"><div class="tgl">14 April 1912, ±23.40</div>'
        '<div class="ket">Menabrak gunung es di Atlantik Utara dan air mulai masuk ke lambung kapal.</div></div>'
        '<div class="langkah"><div class="tgl">15 April 1912, ±02.20</div>'
        '<div class="ket">Kapal patah dan tenggelam. Sekoci yang tersedia tidak cukup untuk semua orang.</div></div>'
        '<div class="langkah akhir"><div class="tgl">15 April 1912, pagi</div>'
        '<div class="ket">Penumpang di sekoci dijemput kapal RMS Carpathia.</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Tiga pelabuhan naik di atas adalah arti kode S (Southampton), C (Cherbourg), dan Q (Queenstown) "
        "pada kolom Embarked di dataset."
    )

    persen = df["Survived"].mean() * 100
    st.markdown(
        '<div class="kotak-row">'
        '<div class="kotak"><div class="t">Mengapa Titanic dipakai untuk machine learning?</div>'
        '<span>Saat evakuasi, awak kapal mendahulukan perempuan dan anak-anak, sementara penumpang kelas atas '
        'umumnya lebih dekat ke dek sekoci. Artinya, data seperti jenis kelamin, usia, dan kelas tiket '
        'berhubungan dengan siapa yang selamat, sehingga cocok dipakai untuk belajar memprediksi.</span></div>'
        '<div class="kotak"><div class="t">Apa itu klasifikasi?</div>'
        '<span>Klasifikasi adalah cara komputer belajar dari data lama untuk menebak kategori data baru. '
        f'Di sini komputer belajar dari {len(df)} penumpang (sebagian dari seluruh orang di kapal, {persen:.1f}% di antaranya selamat), '
        'lalu menebak apakah penumpang lain akan <b>selamat</b> atau <b>tidak selamat</b>.</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Istilah penting untuk pemula"):
        st.markdown(
            """
- **Fitur**: informasi yang dipakai untuk menebak, misalnya kelas tiket, jenis kelamin, dan usia.
- **Target**: hal yang ditebak, yaitu apakah penumpang selamat (kolom Survived).
- **Model**: program hasil belajar dari data yang bisa menebak target untuk penumpang baru.
- **Akurasi**: persentase tebakan yang benar. Akurasi 80% berarti 8 dari 10 tebakan tepat.
- **Median Imputer**: cara mengisi data yang kosong (misalnya usia) dengan nilai tengah dari data yang ada.
- **Scaling**: menyamakan skala angka agar fitur bernilai besar (seperti tarif) tidak mendominasi.
- **PCA**: meringkas banyak fitur menjadi sedikit komponen tanpa membuang banyak informasi.
- **Cross-validation**: menguji model berulang kali pada potongan data berbeda agar hasilnya lebih dapat dipercaya.
"""
        )


# =========================
# 1. BERANDA
# =========================
def beranda():
    st.header("Beranda")
    st.write(
        "Aplikasi ini memprediksi apakah seorang penumpang **RMS Titanic** selamat atau tidak "
        "berdasarkan data seperti kelas tiket, jenis kelamin, usia, tarif, dan kabin. "
        "Seluruh alur machine learning, dari eksplorasi data sampai penerapan model, "
        "bisa diikuti lewat menu di sebelah kiri."
    )

    bagian_titanic()
    kartu_tim()

    st.subheader("Ringkasan Data")
    selamat = int((df["Survived"] == 1).sum())
    tidak = int((df["Survived"] == 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Penumpang", len(df))
    c2.metric("Jumlah Fitur Model", len(FITUR))
    c3.metric("Selamat", f"{selamat} ({selamat / len(df) * 100:.1f}%)")
    c4.metric("Tidak Selamat", f"{tidak} ({tidak / len(df) * 100:.1f}%)")

    # Card algoritma terbaik
    with st.spinner("Menghitung algoritma terbaik..."):
        banding = bandingkan(tuple(FITUR), scaler_aktif())
    terbaik = banding.sort_values("Akurasi CV (5-fold)", ascending=False).iloc[0]
    st.markdown(
        '<div class="terbaik"><div class="ikon">🏆</div><div>'
        '<div class="label">Algoritma Terbaik</div>'
        f'<div class="nama">{escape(terbaik["Algoritma"])}</div>'
        f'<div class="detail">Akurasi CV 5-fold <b>{terbaik["Akurasi CV (5-fold)"] * 100:.2f}%</b> · '
        f'Akurasi uji {terbaik["Akurasi Uji"] * 100:.2f}% · F1-score {terbaik["F1-score"]:.3f} · '
        f'ROC AUC {terbaik["ROC AUC"]:.3f}</div></div></div>',
        unsafe_allow_html=True,
    )

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Distribusi Keselamatan")
        dist = df["diagnosis"].value_counts().reset_index()
        dist.columns = ["Status", "Jumlah"]
        fig = px.pie(dist, names="Status", values="Jumlah",
                     color="Status", color_discrete_map=WARNA, hole=0.4)
        st.plotly_chart(fig, width="stretch")
    with kanan:
        st.subheader("Perbandingan Algoritma")
        urut = banding.sort_values("Akurasi CV (5-fold)")
        fig = px.bar(urut, x="Akurasi CV (5-fold)", y="Algoritma", orientation="h",
                     text=urut["Akurasi CV (5-fold)"].map(lambda v: f"{v * 100:.2f}%"))
        fig.update_traces(marker_color="#1F4E79")
        fig.update_xaxes(range=[0.5, 1.0])
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Penilaian dengan 5-fold cross-validation, scaling: {scaler_aktif()}.")

    st.subheader("Alur Aplikasi")
    st.markdown(
        """
1. **Tentang Dataset**: mengenal kolom dan kualitas data.
2. **Eksplorasi Data (EDA)**: tiga fitur paling berpengaruh dan pola keselamatan.
3. **Preprocessing**: Median Imputer, fitur kabin, encoding, dua teknik scaling, dan split data.
4. **Reduksi Dimensi (PCA)**: 7 komponen utama dan analisis komponen terbaik.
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

    # Tiga fitur paling berpengaruh
    st.subheader("Tiga Fitur Paling Berpengaruh")
    peringkat = fitur_berpengaruh()
    top3 = peringkat.head(3)
    medali = ["🥇", "🥈", "🥉"]
    kartu = ""
    for i, r in top3.iterrows():
        f = r["Fitur"]
        kartu += (
            f'<div class="fakta"><b>{medali[i]} {escape(NAMA_FITUR[f])} ({escape(f)})</b>'
            f'<span>Akurasi turun {r["Pentingnya (%)"]:.1f}% jika diacak · Korelasi {r["Korelasi dengan Survived"]:+.2f}<br>'
            f'{escape(tafsir_fitur(f, r["Korelasi dengan Survived"]))}</span></div>'
        )
    st.markdown(f'<div class="fakta-row">{kartu}</div>', unsafe_allow_html=True)

    urut = peringkat.sort_values("Pentingnya (%)")
    fig = px.bar(urut, x="Pentingnya (%)", y="Fitur", orientation="h",
                 labels={"Pentingnya (%)": "Penurunan akurasi jika fitur diacak (%)"},
                 hover_data={"Korelasi dengan Survived": ":.2f"})
    fig.update_traces(marker_color="#1F4E79")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Pentingnya fitur dihitung dengan permutation importance (Random Forest, 5-fold): "
        "nilai fitur diacak pada data uji, lalu dilihat seberapa turun akurasinya. "
        "Korelasi positif berarti nilai fitur yang lebih besar berhubungan dengan selamat."
    )

    st.divider()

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
            ["Kelas", "Jenis Kelamin", "Embarked", "SibSp", "Parch", "Kabin", "Dek"], key="kat",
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
        if f == "Age":
            st.caption(f"{int(df['Age'].isna().sum())} penumpang tanpa data usia tidak ikut digambar.")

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
    st.write("Data mentah dibersihkan dan diubah ke bentuk numerik sebelum dipakai model.")
    Xtr, Xte, ytr, yte = bagi(FITUR)

    # ---- 1. Median Imputer
    st.subheader("1. Menangani Nilai Kosong (Median Imputer)")
    kosong = raw[["Age", "Fare", "Embarked", "Cabin"]].isna().sum()
    tabel = pd.DataFrame({
        "Kolom": kosong.index,
        "Kosong (data asli)": kosong.values,
        "Persen (%)": (kosong.values / len(raw) * 100).round(1),
        "Penanganan": [
            "Median Imputer (SimpleImputer, strategy='median')",
            "Median Imputer (disiapkan untuk data baru)",
            f"Diisi modus ({STAT['emb_mode']})",
            "Tidak dibuang: diubah menjadi fitur Has_Cabin dan Deck",
        ],
    })
    st.dataframe(tabel, width="stretch", hide_index=True)

    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xi = pd.DataFrame(imp.transform(Xtr), columns=FITUR, index=Xtr.index)
    med_age = imp.statistics_[FITUR.index("Age")]
    c1, c2, c3 = st.columns(3)
    c1.metric("Age kosong di data latih", int(Xtr["Age"].isna().sum()))
    c2.metric("Setelah Median Imputer", int(Xi["Age"].isna().sum()))
    c3.metric("Median Age (dari data latih)", f"{med_age:.1f} tahun")
    st.caption(
        "Median Imputer dipasang di dalam pipeline dan hanya belajar dari data latih, "
        "sehingga nilai pengisi tidak bocor dari data uji. Median dipilih karena tidak terpengaruh nilai ekstrem."
    )
    k1, k2 = st.columns(2)
    k1.plotly_chart(px.histogram(Xtr, x="Age", nbins=30, title="Age sebelum imputasi"), width="stretch")
    k2.plotly_chart(px.histogram(Xi, x="Age", nbins=30, title="Age setelah Median Imputer"), width="stretch")

    # ---- 2. Cabin
    st.subheader("2. Kolom Cabin Tetap Dipakai")
    pct = raw["Cabin"].isna().mean() * 100
    st.write(
        f"Cabin kosong pada **{pct:.0f}%** penumpang, tetapi tidak dibuang. Ada atau tidaknya data kabin "
        "ternyata berkaitan dengan keselamatan, jadi Cabin diubah menjadi dua fitur:"
    )
    st.markdown(
        "- **Has_Cabin**: 1 jika data kabin tercatat, 0 jika kosong.\n"
        "- **Deck**: huruf pertama kabin menjadi nomor dek (A/T = 1, B = 2, ... G = 7, tidak diketahui = 0)."
    )
    contoh = pd.concat(
        [raw.loc[raw["Cabin"].notna(), ["Cabin"]].head(8),
         df.loc[raw["Cabin"].notna(), ["Has_Cabin", "Deck", "Dek"]].head(8)], axis=1)
    st.dataframe(contoh, width="stretch", hide_index=True)
    sel = df.groupby("Dek")["Survived"].agg(["mean", "count"]).reset_index()
    sel["Persentase Selamat (%)"] = (sel["mean"] * 100).round(1)
    fig = px.bar(sel, x="Dek", y="Persentase Selamat (%)", text="Persentase Selamat (%)",
                 hover_data={"count": True, "mean": False})
    fig.update_traces(marker_color="#1F4E79")
    st.plotly_chart(fig, width="stretch")

    # ---- 3. Hapus kolom & encoding
    st.subheader("3. Menghapus Kolom Identitas")
    st.write("**PassengerId**, **Name**, dan **Ticket** tidak dipakai karena hanya berupa identitas.")

    st.subheader("4. Encoding Data Kategorikal")
    st.markdown(
        "- **Sex**: male → 0, female → 1.\n"
        "- **Embarked**: one-hot menjadi `Embarked_C`, `Embarked_Q`, `Embarked_S`."
    )
    contoh = pd.concat([raw[["Sex", "Embarked"]].head(6),
                        df[["Sex", "Embarked_C", "Embarked_Q", "Embarked_S"]].head(6)
                        .add_suffix(" (encoded)")], axis=1)
    st.dataframe(contoh, width="stretch")

    # ---- 5. Scaling
    st.subheader("5. Scaling: Dua Teknik")
    st.markdown(
        "- **Standarisasi (StandardScaler)**: `z = (x − rata-rata) / simpangan baku`. Hasilnya berpusat di 0 dengan simpangan baku 1.\n"
        "- **Normalisasi (MinMaxScaler)**: `x' = (x − min) / (max − min)`. Hasilnya berada pada rentang 0 sampai 1."
    )
    st.caption("Scaler dipasang (fit) hanya pada data latih setelah Median Imputer, lalu dipakai untuk data uji.")

    def stat_scaler(nama):
        Z = pd.DataFrame(SCALER[nama]().fit_transform(Xi), columns=FITUR)
        return pd.DataFrame({
            "Rata-rata": Z.mean(), "Std": Z.std(ddof=0), "Min": Z.min(), "Maks": Z.max(),
        }).round(3)

    a, b = st.columns(2)
    nama_std, nama_mm = list(SCALER)
    with a:
        st.markdown("**Standarisasi**")
        st.dataframe(stat_scaler(nama_std), width="stretch")
    with b:
        st.markdown("**Normalisasi**")
        st.dataframe(stat_scaler(nama_mm), width="stretch")
    st.caption("Cek kestabilan: setelah standarisasi, rata-rata = 0 dan Std = 1. Setelah normalisasi, Min = 0 dan Maks = 1.")

    f = st.selectbox("Lihat pengaruh pada fitur:", FITUR_NUM, index=4, key="scale_f")
    asli = Xi[[f]]
    z_std = pd.DataFrame(StandardScaler().fit_transform(asli), columns=[f])
    z_mm = pd.DataFrame(MinMaxScaler().fit_transform(asli), columns=[f])
    h1, h2, h3 = st.columns(3)
    h1.plotly_chart(px.histogram(asli, x=f, nbins=30, title="Sebelum scaling"), width="stretch")
    h2.plotly_chart(px.histogram(z_std, x=f, nbins=30, title="Standarisasi"), width="stretch")
    h3.plotly_chart(px.histogram(z_mm, x=f, nbins=30, title="Normalisasi"), width="stretch")
    miring = float(Xi[f].skew())
    if abs(miring) > 1:
        st.warning(
            f"Distribusi {f} sangat miring (skewness {miring:.2f}) dan punya nilai ekstrem. "
            "Standarisasi dan normalisasi tidak mengubah bentuk distribusi, hanya skalanya."
        )

    st.markdown("**Uji kestabilan pada model yang peka skala**")
    with st.spinner("Menguji dua teknik scaling..."):
        uji = bandingkan_scaler()
    tampil = uji.assign(Hasil=lambda t: (t["Rata-rata"] * 100).map("{:.2f}%".format)
                        + " ± " + (t["Std"] * 100).map("{:.2f}".format))
    st.dataframe(tampil.pivot(index="Algoritma", columns="Scaling", values="Hasil"), width="stretch")
    fig = px.bar(uji, x="Algoritma", y="Rata-rata", color="Scaling", barmode="group", error_y="Std")
    fig.update_yaxes(range=[0.6, 0.9])
    st.plotly_chart(fig, width="stretch")
    ringkas = uji.groupby("Scaling")[["Rata-rata", "Std"]].mean()
    unggul = ringkas["Rata-rata"].idxmax()
    stabil = ringkas["Std"].idxmin()
    st.info(
        f"Akurasi rata-rata tertinggi: **{unggul}** ({ringkas.loc[unggul, 'Rata-rata'] * 100:.2f}%). "
        f"Paling stabil (Std terkecil antar fold): **{stabil}**. "
        "Evaluasi memakai 5-fold yang diulang 3 kali, ± adalah simpangan baku antar lipatan. "
        "Decision Tree dan Random Forest tidak terpengaruh scaling."
    )
    pilih_scaler("pre")

    # ---- 6. Split
    st.subheader("6. Pembagian Data Latih dan Uji")
    c1, c2 = st.columns(2)
    c1.metric("Data latih (80%)", len(Xtr))
    c2.metric("Data uji (20%)", len(Xte))
    komposisi = pd.DataFrame({
        "Data Latih (%)": (ytr.value_counts(normalize=True) * 100).round(1),
        "Data Uji (%)": (yte.value_counts(normalize=True) * 100).round(1),
    }).rename(index=LABEL)
    st.dataframe(komposisi, width="stretch")
    st.caption("Pembagian memakai stratifikasi sehingga proporsi selamat dan tidak selamat tetap seimbang.")

    st.success(f"Data siap dipakai: {len(FITUR)} fitur numerik. Nilai kosong ditangani Median Imputer di dalam pipeline.")
    st.dataframe(df[["diagnosis"] + FITUR].head(10), width="stretch")


# =========================
# 5. REDUKSI DIMENSI (PCA)
# =========================
def reduksi_pca():
    st.header("Reduksi Dimensi (PCA)")
    st.write(
        "PCA meringkas banyak fitur menjadi beberapa **komponen utama** yang menangkap "
        "variasi terbesar pada data. Data lebih dulu diisi Median Imputer dan distandarisasi."
    )

    var, comps, skor = analisis_pca()
    N = len(FITUR)
    kum = np.cumsum(var) * 100
    n = st.slider("Jumlah komponen PCA", 2, N, N_PCA, key="pca_n")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur asli", N)
    c2.metric("Komponen dipakai", n)
    c3.metric("Varians terjelaskan", f"{kum[n - 1]:.2f}%")
    c4.metric("Proporsi dimensi dipakai", f"{n / N * 100:.1f}%")
    st.success(
        f"**{n} komponen** dari {N} fitur ({n / N * 100:.1f}% dari jumlah dimensi) "
        f"mempertahankan **{kum[n - 1]:.2f}%** informasi (varians) data. "
        f"Informasi yang hilang hanya {100 - kum[n - 1]:.2f}%."
    )

    st.subheader("Varians yang Dijelaskan")
    nama = [f"PC{i + 1}" for i in range(N)]
    scree = pd.DataFrame({
        "Komponen": nama, "Varians (%)": (var * 100).round(2), "Kumulatif (%)": kum.round(2),
        "Status": np.where(np.arange(N) < n, f"Dipakai ({n} komponen)", "Tidak dipakai"),
    })
    fig = px.bar(scree, x="Komponen", y="Varians (%)", color="Status",
                 color_discrete_map={f"Dipakai ({n} komponen)": "#1F4E79", "Tidak dipakai": "#B8C7DA"})
    fig.add_scatter(x=scree["Komponen"], y=scree["Kumulatif (%)"],
                    mode="lines+markers", name="Kumulatif (%)", line=dict(color="#C9A227"))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Proyeksi 2 Dimensi")
    pdf = pd.DataFrame(skor[:, :2], columns=["PC1", "PC2"])
    pdf["diagnosis"] = df["diagnosis"].values
    fig = px.scatter(pdf, x="PC1", y="PC2", color="diagnosis",
                     color_discrete_map=WARNA, opacity=0.7)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Analisis Komponen")
    tk = tabel_komponen().head(n)
    st.dataframe(
        tk.style.format({"Varians (%)": "{:.2f}", "Kumulatif (%)": "{:.2f}",
                         "|Korelasi| dengan Survived": "{:.3f}", "Akurasi 1 Komponen": "{:.3f}"}),
        width="stretch", hide_index=True,
    )
    terbaik = tk.sort_values("Akurasi 1 Komponen", ascending=False).iloc[0]
    terbesar = tk.iloc[0]
    st.success(
        f"**Komponen terbaik: {terbaik['Komponen']}.** Dipakai sendirian, komponen ini sudah mencapai akurasi "
        f"{terbaik['Akurasi 1 Komponen'] * 100:.1f}% "
        f"(|korelasi| dengan keselamatan {terbaik['|Korelasi| dengan Survived']:.2f}). "
        f"Fitur yang dominan: {terbaik['Fitur Dominan']}."
    )
    if terbaik["Komponen"] != terbesar["Komponen"]:
        st.info(
            f"Komponen dengan varians terbesar adalah {terbesar['Komponen']} ({terbesar['Varians (%)']:.1f}%), "
            f"tetapi bukan yang terbaik untuk membedakan selamat dan tidak. Varians besar belum tentu berarti "
            f"berguna bagi klasifikasi, karena PCA tidak melihat label."
        )
    else:
        st.info(
            f"{terbesar['Komponen']} sekaligus memiliki varians terbesar ({terbesar['Varians (%)']:.1f}%) "
            "dan paling berguna untuk membedakan selamat dan tidak."
        )

    st.subheader("Kontribusi Fitur pada Komponen (Loadings)")
    load = pd.DataFrame(comps[:n], index=nama[:n], columns=FITUR).round(2)
    fig = px.imshow(load, text_auto=True, aspect="auto",
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Pengaruh Jumlah Komponen terhadap Akurasi (SVM)")
    hasil, dasar = akurasi_per_komponen()
    fig = px.line(hasil, x="Jumlah Komponen", y="Akurasi CV", markers=True)
    fig.add_hline(y=dasar, line_dash="dash", line_color="#B3261E",
                  annotation_text="Tanpa PCA", annotation_position="bottom right")
    st.plotly_chart(fig, width="stretch")
    akurasi_n = float(hasil.loc[hasil["Jumlah Komponen"] == n, "Akurasi CV"].iloc[0])
    st.info(
        f"Dengan {n} komponen, akurasi CV SVM adalah **{akurasi_n * 100:.2f}%**, "
        f"dibanding **{dasar * 100:.2f}%** tanpa PCA ({N} fitur). "
        "Jadi PCA di sini meringkas dimensi tanpa kehilangan banyak akurasi."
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
    st.caption(f"Pipeline: Median Imputer → {scaler_aktif()} → SVM. Teknik scaling diatur di halaman Preprocessing.")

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
            pipe = make_pipeline(*langkah_dasar(), SVC(random_state=42))
            grid = {"svc__kernel": kernel, "svc__C": C_list, "svc__gamma": gamma_list}
            cv = StratifiedKFold(cv_k, shuffle=True, random_state=42)
            if metode == "Grid Search":
                cari = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=-1)
            else:
                cari = RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, total), cv=cv,
                                          scoring=scoring, random_state=42, n_jobs=-1)
            with st.spinner("Mencari parameter terbaik..."):
                cari.fit(Xtr, ytr)

            dasar = make_pipeline(*langkah_dasar(), SVC(random_state=42)).fit(Xtr, ytr)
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
    scaler = pilih_scaler("model")

    pakai_pca = st.checkbox("Gunakan PCA sebelum model")
    pca_n = None
    if pakai_pca and len(fitur) >= 2:
        pca_n = st.slider("Jumlah komponen PCA", 1, len(fitur), min(N_PCA, len(fitur)))

    if len(fitur) < 2:
        st.warning("Pilih minimal 2 fitur sebelum menjalankan model.")
        return

    if st.button("Jalankan Model", type="primary"):
        model, Xte, yte = latih(fitur, algo, param, pca_n, scaler)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        skor_cv = cross_val_score(buat_model(algo, param, pca_n, scaler),
                                  df[fitur], df["Survived"], cv=cv)

        st.success(f"Akurasi data uji: {accuracy_score(yte, pred) * 100:.2f}%")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Precision", f"{precision_score(yte, pred):.3f}")
        c2.metric("Recall", f"{recall_score(yte, pred):.3f}")
        c3.metric("F1-score", f"{f1_score(yte, pred):.3f}")
        c4.metric("ROC AUC", f"{roc_auc_score(yte, proba):.3f}")
        c5.metric("Akurasi CV (5-fold)", f"{skor_cv.mean() * 100:.2f}%",
                  help=f"Simpangan baku: {skor_cv.std() * 100:.2f}%")
        st.caption(f"Metrik dihitung dengan kelas positif = Selamat. Pipeline: Median Imputer → {scaler}.")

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
            hasil = bandingkan(tuple(fitur), scaler)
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
    st.caption(f"Pipeline: Median Imputer → {scaler_aktif()} (diatur di Preprocessing / Modelling).")

    st.subheader("Input Data Penumpang")
    kiri, kanan = st.columns(2)
    pclass = kiri.selectbox("Kelas tiket (Pclass):", [1, 2, 3], index=2)
    sex_txt = kanan.selectbox("Jenis kelamin:", ["Laki-laki", "Perempuan"])
    umur = kiri.slider("Usia (Age)", 0.0, 80.0, float(STAT["age_med"]), step=1.0)
    fare = kanan.slider("Tarif (Fare)", 0.0, float(df["Fare"].max()), float(STAT["fare_med"]), step=0.5)
    sibsp = kiri.slider("Saudara / pasangan di kapal (SibSp)", 0, 8, 0)
    parch = kanan.slider("Orang tua / anak di kapal (Parch)", 0, 6, 0)
    dek = kiri.selectbox("Dek kabin (Cabin):", ["Tidak diketahui", "A", "B", "C", "D", "E", "F", "G"])
    pelabuhan = kanan.selectbox(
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
            "Has_Cabin": 0 if dek == "Tidak diketahui" else 1,
            "Deck": DECK_MAP.get(dek, 0),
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
        f"Kolom wajib: `{', '.join(KOLOM_WAJIB)}`. Kolom `Cabin` bersifat opsional "
        "(dipakai untuk Has_Cabin dan Deck). Kolom lain (misalnya Name atau PassengerId) boleh ada. "
        "Nilai kosong pada Age dan Fare diisi otomatis oleh Median Imputer."
    )

    contoh = raw[["PassengerId", "Name"] + KOLOM_WAJIB + ["Cabin"]].head(10)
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
            olahan = olah(data, STAT["emb_mode"])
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
        hasil = bandingkan(tuple(FITUR), scaler_aktif())
    terbaik = hasil.sort_values("Akurasi CV (5-fold)", ascending=False).iloc[0]
    top3 = fitur_berpengaruh().head(3)
    tk = tabel_komponen()
    var7 = tk["Kumulatif (%)"].iloc[N_PCA - 1]
    komp = tk.head(N_PCA).sort_values("Akurasi 1 Komponen", ascending=False).iloc[0]

    def rate(mask):
        return df.loc[mask, "Survived"].mean() * 100

    perempuan, laki = rate(df["Sex"] == 1), rate(df["Sex"] == 0)
    k1, k3 = rate(df["Pclass"] == 1), rate(df["Pclass"] == 3)
    kabin, nokabin = rate(df["Has_Cabin"] == 1), rate(df["Has_Cabin"] == 0)
    tiga = ", ".join(NAMA_FITUR[f].lower() for f in top3["Fitur"])

    st.subheader("Kesimpulan")
    st.markdown(
        f"""
- Dari **{len(df)} penumpang**, sebanyak **{df['Survived'].mean() * 100:.1f}%** selamat.
- Tiga fitur paling berpengaruh: **{tiga}**.
- **Jenis kelamin**: perempuan selamat **{perempuan:.1f}%**, laki-laki hanya **{laki:.1f}%**.
- **Kelas tiket**: kelas 1 selamat **{k1:.1f}%**, kelas 3 hanya **{k3:.1f}%**.
- **Kabin**: penumpang dengan data kabin selamat **{kabin:.1f}%**, tanpa data kabin **{nokabin:.1f}%**. Karena itu Cabin dipertahankan sebagai fitur.
- Nilai usia yang kosong diisi **Median Imputer** di dalam pipeline sehingga tidak ada kebocoran data.
- Dua teknik scaling (standarisasi dan normalisasi) dibandingkan di halaman Preprocessing; yang dipakai saat ini: **{scaler_aktif()}**.
- **PCA {N_PCA} komponen** dari {len(FITUR)} fitur mempertahankan **{var7:.2f}%** varians. Komponen terbaik adalah **{komp['Komponen']}** ({komp['Akurasi 1 Komponen'] * 100:.1f}% akurasi sendirian).
- Dari 5 algoritma yang dibandingkan, **{terbaik['Algoritma']}** memberi akurasi cross-validation tertinggi, yaitu **{terbaik['Akurasi CV (5-fold)'] * 100:.2f}%** (akurasi data uji {terbaik['Akurasi Uji'] * 100:.2f}%).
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
1. **Tambah fitur baru**: ambil gelar dari kolom Name (Mr, Mrs, Miss, Master) dan buat `FamilySize = SibSp + Parch + 1`.
2. **Isi usia yang kosong lebih cerdas**, misalnya median per gelar atau per kelas, bukan satu median untuk semua.
3. **Tangani Fare yang sangat miring** dengan transformasi log atau RobustScaler agar scaling lebih stabil.
4. **Coba model lain** seperti Gradient Boosting atau XGBoost, dan gabungkan beberapa model (ensemble).
5. **Gunakan cross-validation** saat membandingkan model karena data uji hanya sekitar 180 baris, sehingga hasilnya mudah berubah.
"""
    )

    st.subheader("Keterbatasan")
    st.warning(
        "Dataset hanya memuat 891 penumpang dan fitur yang tersedia terbatas. Data kabin banyak yang kosong. "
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
anggota_html = "".join(
    f'<b>{escape(a["Nama"])}</b><br>NIM {escape(a["NIM"])}<br>' for a in ANGGOTA
)
st.sidebar.markdown(
    '<div class="side-id">'
    f'<b>{escape(KELOMPOK["Nama Kelompok"])}</b><br>{anggota_html}'
    f'Dospem: {escape(KELOMPOK["Dosen Pembimbing"])}'
    '</div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("Proyek Machine Learning - Klasifikasi Titanic")
