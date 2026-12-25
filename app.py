import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# =====================================================================
# KONFIGURASI HALAMAN
# =====================================================================
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja | UAS Bengkod",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0f4c81 0%, #1d70b8 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            color: white;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: white;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            opacity: 0.92;
        }
        .pred-box-high {
            background-color: #fdecea;
            border-left: 6px solid #d93025;
            padding: 1.1rem 1.3rem;
            border-radius: 8px;
            margin-bottom: 1rem;
        }
        .pred-box-low {
            background-color: #e6f4ea;
            border-left: 6px solid #188038;
            padding: 1.1rem 1.3rem;
            border-radius: 8px;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# KONSTANTA & HELPER PREPROCESSING
# =====================================================================
TARGET_COL = "ingin_pindah_kerja"

PLACEHOLDER_VALUES = {
    "-", "--", "?", "", "na", "n/a", "null",
    "none", "unknown", "tidak diketahui", "tidak diisi",
}

ATURAN_RENTANG = {
    "indeks_pembangunan_kota": (0, 1),
    "jam_pelatihan": (0, None),
    "skor_tes_awal": (0, 100),
    "jumlah_modul_selesai": (0, None),
    "skor_kepuasan_kerja": (0, 100),
    "persentase_kenaikan_gaji": (0, None),
    "jarak_rumah_ke_kantor_km": (0, None),
    "estimasi_gaji_bulanan_juta": (0, None),
}

LEAKAGE_AND_ID_COLS = [
    "id_peserta",
    "sudah_ajukan_resign",
    "kode_departemen_asal",
]


def normalize_experience(val):
    if not isinstance(val, str):
        return val
    s = val.strip().casefold()
    if s in PLACEHOLDER_VALUES:
        return np.nan
    s = s.replace(" tahun", "").strip()
    return s


class IQRClipper(BaseEstimator, TransformerMixin):
    """Membatasi outlier numerik berdasarkan batas IQR data latih."""

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_bound_ = q1 - self.factor * iqr
        self.upper_bound_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_bound_, self.upper_bound_)


def resolve_csv_path():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "UAS_DS_BENGKOD.csv"),
        "UAS_DS_BENGKOD.csv",
        "/content/UAS_DS_BENGKOD.csv",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


@st.cache_data(show_spinner="Memuat dan membersihkan dataset...")
def load_and_clean_data(csv_path: str):
    df_raw = pd.read_csv(csv_path)
    df_clean = df_raw.copy()

    # Audit kualitas awal
    audit_rows = []
    for col in df_raw.columns:
        n_miss = int(df_raw[col].isna().sum())
        n_ph = 0
        if pd.api.types.is_object_dtype(df_raw[col]) or pd.api.types.is_string_dtype(df_raw[col]):
            n_ph = int(
                df_raw[col].dropna().astype(str).str.strip().str.casefold()
                .isin(PLACEHOLDER_VALUES)
                .sum()
            )
        n_rng = 0
        if col in ATURAN_RENTANG:
            mn, mx = ATURAN_RENTANG[col]
            v = pd.to_numeric(df_raw[col], errors="coerce")
            cond = pd.Series(False, index=df_raw.index)
            if mn is not None:
                cond |= v < mn
            if mx is not None:
                cond |= v > mx
            n_rng = int(cond.sum())
        tot = n_miss + n_ph + n_rng
        audit_rows.append({
            "Kolom": col,
            "Tipe Data": str(df_raw[col].dtype),
            "Missing (NaN)": n_miss,
            "Placeholder": n_ph,
            "Di Luar Rentang": n_rng,
            "Total Bermasalah": tot,
            "Bermasalah (%)": round(tot / len(df_raw) * 100, 2),
            "Nilai Unik": int(df_raw[col].nunique(dropna=True)),
        })
    audit_df = pd.DataFrame(audit_rows).sort_values("Total Bermasalah", ascending=False).reset_index(drop=True)

    # Validasi target & hapus duplikat
    if TARGET_COL in df_clean.columns:
        df_clean[TARGET_COL] = pd.to_numeric(df_clean[TARGET_COL], errors="coerce")
        df_clean = df_clean[df_clean[TARGET_COL].isin([0, 1])].copy()
        df_clean[TARGET_COL] = df_clean[TARGET_COL].astype(int)
    df_clean = df_clean.drop_duplicates().copy()

    # Normalisasi string & placeholder
    for col in df_clean.select_dtypes(include=["object", "category", "string"]).columns:
        if col == TARGET_COL:
            continue
        df_clean[col] = df_clean[col].apply(
            lambda x: np.nan
            if (isinstance(x, str) and x.strip().casefold() in PLACEHOLDER_VALUES)
            else (x.strip().casefold() if isinstance(x, str) else x)
        )

    # Perbaikan anomali umum pada data asli
    if "ukuran_perusahaan" in df_clean.columns:
        df_clean["ukuran_perusahaan"] = df_clean["ukuran_perusahaan"].replace({"oct-49": "10-49"})
    if "lama_pengalaman_thn" in df_clean.columns:
        df_clean["lama_pengalaman_thn"] = df_clean["lama_pengalaman_thn"].apply(normalize_experience)

    # Nilai di luar rentang logis -> NaN
    for col, (mn, mx) in ATURAN_RENTANG.items():
        if col not in df_clean.columns:
            continue
        v = pd.to_numeric(df_clean[col], errors="coerce")
        cond = pd.Series(False, index=df_clean.index)
        if mn is not None:
            cond |= v < mn
        if mx is not None:
            cond |= v > mx
        df_clean.loc[cond, col] = np.nan

    # Ekstraksi tanggal
    if "tanggal_daftar" in df_clean.columns:
        tgl = pd.to_datetime(df_clean["tanggal_daftar"], errors="coerce")
        df_clean["tahun_daftar"] = tgl.dt.year
        df_clean["bulan_daftar"] = tgl.dt.month
        df_clean = df_clean.drop(columns=["tanggal_daftar"])

    # Hapus kolom ID, leakage, & kardinalitas ekstrem
    drop_existing = [c for c in LEAKAGE_AND_ID_COLS if c in df_clean.columns]
    df_model = df_clean.drop(columns=drop_existing).copy()

    return df_raw, df_model, audit_df


def clean_input_dataframe(df_in: pd.DataFrame, expected_cols: list, cat_cols: list) -> pd.DataFrame:
    df_p = df_in.copy()

    for col in df_p.select_dtypes(include=["object", "category", "string"]).columns:
        df_p[col] = df_p[col].apply(
            lambda x: np.nan
            if (isinstance(x, str) and x.strip().casefold() in PLACEHOLDER_VALUES)
            else (x.strip().casefold() if isinstance(x, str) else x)
        )

    if "ukuran_perusahaan" in df_p.columns:
        df_p["ukuran_perusahaan"] = df_p["ukuran_perusahaan"].replace({"oct-49": "10-49"})
    if "lama_pengalaman_thn" in df_p.columns:
        df_p["lama_pengalaman_thn"] = df_p["lama_pengalaman_thn"].apply(normalize_experience)

    for col, (mn, mx) in ATURAN_RENTANG.items():
        if col not in df_p.columns:
            continue
        v = pd.to_numeric(df_p[col], errors="coerce")
        cond = pd.Series(False, index=df_p.index)
        if mn is not None:
            cond |= v < mn
        if mx is not None:
            cond |= v > mx
        df_p.loc[cond, col] = np.nan

    if "tanggal_daftar" in df_p.columns and "tahun_daftar" not in df_p.columns:
        tgl = pd.to_datetime(df_p["tanggal_daftar"], errors="coerce")
        df_p["tahun_daftar"] = tgl.dt.year
        df_p["bulan_daftar"] = tgl.dt.month

    for col in expected_cols:
        if col not in df_p.columns:
            df_p[col] = np.nan

    df_p = df_p[expected_cols].copy()
    for col in cat_cols:
        df_p[col] = df_p[col].astype(object).where(df_p[col].notna(), np.nan)
    return df_p


@st.cache_resource(show_spinner="Melatih 3 model Machine Learning (hanya sekali)...")
def train_models(csv_path: str):
    _, df_model, _ = load_and_clean_data(csv_path)

    X = df_model.drop(columns=[TARGET_COL]).copy()
    y = df_model[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=np.number).columns.tolist()

    for col in cat_cols:
        X_train[col] = X_train[col].astype(object).where(X_train[col].notna(), np.nan)
        X_test[col] = X_test[col].astype(object).where(X_test[col].notna(), np.nan)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerik",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("outlier", IQRClipper(factor=1.5)),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "kategorikal",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    # Gunakan solver default (lbfgs) agar bebas deprecation warning di scikit-learn 1.10+
    models = {
        "Random Forest": Pipeline([
            ("preprocessing", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=150,
                min_samples_split=10,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "Voting Classifier": Pipeline([
            ("preprocessing", preprocessor),
            ("model", VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)),
                    ("rf", RandomForestClassifier(
                        n_estimators=100, min_samples_split=10, max_features="sqrt",
                        class_weight="balanced", random_state=42, n_jobs=-1
                    )),
                    ("dt", DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42)),
                ],
                voting="soft",
                weights=[2, 2, 1],
            )),
        ]),
        "Logistic Regression": Pipeline([
            ("preprocessing", preprocessor),
            ("model", LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)),
        ]),
    }

    metrics_rows = []
    cm_dict = {}
    roc_dict = {}
    class_rep_rows = []

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        auc = roc_auc_score(y_test, y_prob)

        metrics_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": auc,
            "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
            "Specificity": spec,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        })

        cm_dict[name] = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fpr_c, tpr_c, _ = roc_curve(y_test, y_prob)
        roc_dict[name] = (fpr_c, tpr_c, auc)

        rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        for key, label in [
            ("0", "Tidak Pindah (0)"),
            ("1", "Ingin Pindah (1)"),
            ("macro avg", "Macro Avg"),
            ("weighted avg", "Weighted Avg"),
        ]:
            class_rep_rows.append({
                "Model": name,
                "Kelas": label,
                "Precision": rep[key]["precision"],
                "Recall": rep[key]["recall"],
                "F1-Score": rep[key]["f1-score"],
                "Support": int(rep[key]["support"]),
            })

    metrics_df = pd.DataFrame(metrics_rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    class_rep_df = pd.DataFrame(class_rep_rows)

    # Ringkasan default untuk form input
    num_stats = {}
    for col in num_cols:
        s = X[col].dropna()
        num_stats[col] = {
            "min": float(s.min()),
            "median": float(s.median()),
            "max": float(s.max()),
        }

    cat_options = {}
    for col in cat_cols:
        vc = X[col].dropna().value_counts()
        cat_options[col] = vc.index.tolist()

    return {
        "models": models,
        "metrics_df": metrics_df,
        "cm_dict": cm_dict,
        "roc_dict": roc_dict,
        "class_rep_df": class_rep_df,
        "expected_cols": X.columns.tolist(),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "num_stats": num_stats,
        "cat_options": cat_options,
        "split_info": {
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_pos_train": int((y_train == 1).sum()),
            "n_pos_test": int((y_test == 1).sum()),
        },
    }


# =====================================================================
# HEADER & SIDEBAR
# =====================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>📊 Dashboard Prediksi Keinginan Pindah Kerja</h1>
        <p>UAS Bengkel Koding Data Science &bull; Analisis Peserta Pelatihan &bull; Preprocessing, Evaluasi Model &amp; Prediksi Interaktif</p>
    </div>
    """,
    unsafe_allow_html=True,
)

csv_path = resolve_csv_path()
if csv_path is None:
    st.error(
        "File `UAS_DS_BENGKOD.csv` tidak ditemukan di repository maupun `/content/`. "
        "Pastikan file CSV berada di folder yang sama dengan `app.py`."
    )
    st.stop()

df_raw, df_model, audit_df = load_and_clean_data(csv_path)
bundle = train_models(csv_path)
metrics_df = bundle["metrics_df"]
best_model_name = metrics_df.iloc[0]["Model"]

with st.sidebar:
    st.title("Navigasi")
    menu = st.radio(
        "Pilih Halaman",
        [
            "🏠 Overview & EDA",
            "🤖 Performa & Tabel Model",
            "🎯 Prediksi Peserta",
            "📂 Prediksi Batch (CSV)",
        ],
    )
    st.markdown("---")
    st.subheader("Model Terbaik")
    best_row = metrics_df.iloc[0]
    st.success(f"**{best_model_name}**")
    st.metric("F1-Score", f"{best_row['F1-Score']:.4f}")
    st.metric("ROC-AUC", f"{best_row['ROC-AUC']:.4f}")
    st.metric("Accuracy", f"{best_row['Accuracy']:.4f}")
    st.markdown("---")
    st.caption(
        "Dataset: `UAS_DS_BENGKOD.csv`\n\n"
        f"Baris: **{len(df_raw):,}** | Kolom awal: **{df_raw.shape[1]}**\n\n"
        "Fitur *leakage* (`sudah_ajukan_resign`) & ID (`id_peserta`, `kode_departemen_asal`) telah dihapus."
    )


# =====================================================================
# HALAMAN 1: OVERVIEW & EDA
# =====================================================================
if menu == "🏠 Overview & EDA":
    n_total = len(df_raw)
    n_pos = int((df_raw[TARGET_COL] == 1).sum())
    n_neg = int((df_raw[TARGET_COL] == 0).sum())
    pct_pos = n_pos / n_total * 100
    n_miss = int(df_raw.isna().sum().sum())
    n_ph = int(audit_df["Placeholder"].sum())
    n_rng = int(audit_df["Di Luar Rentang"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Peserta", f"{n_total:,}")
    c2.metric("Ingin Pindah (1)", f"{n_pos:,}", f"{pct_pos:.1f}%")
    c3.metric("Missing (NaN)", f"{n_miss:,}")
    c4.metric("Placeholder", f"{n_ph:,}")
    c5.metric("Di Luar Rentang", f"{n_rng:,}")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Distribusi Variabel Target")
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(
            ["Tidak Pindah (0)", "Ingin Pindah (1)"],
            [n_neg, n_pos],
            color=["#4e79a7", "#e15759"],
            width=0.55,
        )
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 250,
                f"{int(b.get_height()):,}",
                ha="center",
                fontweight="bold",
            )
        ax.set_ylabel("Jumlah Peserta")
        ax.set_title(f"Rasio Ketidakseimbangan: {n_neg/max(n_pos,1):.2f} : 1")
        ax.set_ylim(0, max(n_neg, n_pos) * 1.15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_r:
        st.subheader("Top 10 Kolom dengan Masalah Nilai")
        top_issue = audit_df.head(10).sort_values("Total Bermasalah", ascending=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(top_issue["Kolom"], top_issue["Total Bermasalah"], color="#f28e2b")
        ax.set_xlabel("Jumlah Nilai Bermasalah (NaN + Placeholder + Rentang)")
        ax.set_title("Audit Kualitas Data Terbanyak")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Tabel Audit Kualitas Data per Kolom")
    st.dataframe(
        audit_df.style.format({"Bermasalah (%)": "{:.2f}%"}).background_gradient(
            subset=["Total Bermasalah", "Bermasalah (%)"], cmap="YlOrRd"
        ),
        use_container_width=True,
        height=350,
    )

    st.markdown("---")
    tab_a, tab_b, tab_c = st.tabs([
        "📊 Tingkat Pindah per Kategori",
        "🔥 Korelasi & Statistik Numerik",
        "🧾 Preview Dataset",
    ])

    with tab_a:
        kat_pilihan = [
            c for c in bundle["cat_cols"]
            if df_model[c].nunique(dropna=True) <= 25
        ]
        selected_kat = st.selectbox("Pilih Fitur Kategorikal:", kat_pilihan)
        ct_df = df_model[[selected_kat, TARGET_COL]].copy()
        ct_df[selected_kat] = ct_df[selected_kat].fillna("(kosong)")
        ct = pd.crosstab(ct_df[selected_kat], ct_df[TARGET_COL])
        for k in (0, 1):
            if k not in ct.columns:
                ct[k] = 0
        ct = ct[[0, 1]].rename(columns={0: "Tidak Pindah (0)", 1: "Ingin Pindah (1)"})
        ct["Total"] = ct["Tidak Pindah (0)"] + ct["Ingin Pindah (1)"]
        ct["Rate Pindah (%)"] = np.where(ct["Total"] > 0, ct["Ingin Pindah (1)"] / ct["Total"] * 100, 0.0)
        ct = ct.sort_values("Rate Pindah (%)", ascending=False).reset_index()

        c_t1, c_t2 = st.columns([1.2, 1])
        with c_t1:
            st.dataframe(
                ct.style.format({"Rate Pindah (%)": "{:.2f}%"}).background_gradient(
                    subset=["Rate Pindah (%)"], cmap="RdYlGn_r", vmin=0, vmax=100
                ),
                use_container_width=True,
            )
        with c_t2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=ct.head(12), y=selected_kat, x="Rate Pindah (%)", color="#1d70b8", ax=ax)
            ax.set_title(f"Rate Ingin Pindah (%) — {selected_kat}")
            ax.set_xlim(0, 100)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab_b:
        num_all = df_model.select_dtypes(include=np.number).columns.tolist()
        corr = df_model[num_all].corr()
        col_h1, col_h2 = st.columns([1.2, 1])
        with col_h1:
            st.subheader("Heatmap Korelasi Fitur Numerik")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.4, ax=ax)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_h2:
            st.subheader("Statistik Deskriptif Numerik")
            desc = df_model[num_all].describe().T[["count", "mean", "50%", "std", "min", "max"]]
            desc = desc.rename(columns={"50%": "median"})
            st.dataframe(desc.round(3), use_container_width=True, height=380)

    with tab_c:
        pilihan_data = st.radio("Tampilkan:", ["Data Bersih (Siap Modeling)", "Data Mentah (Asli)"], horizontal=True)
        src_preview = df_model if "Bersih" in pilihan_data else df_raw
        st.dataframe(src_preview.head(100), use_container_width=True)


# =====================================================================
# HALAMAN 2: PERFORMA & TABEL MODEL
# =====================================================================
elif menu == "🤖 Performa & Tabel Model":
    si = bundle["split_info"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Data Latih (80%)", f"{si['n_train']:,}")
    m2.metric("Data Uji (20%)", f"{si['n_test']:,}")
    m3.metric("Model Terbaik (F1)", best_model_name)
    m4.metric("F1-Score Tertinggi", f"{metrics_df.iloc[0]['F1-Score']:.4f}")

    st.info(
        "Pipeline preprocessing: validasi target, hapus duplikat, normalisasi teks & perbaikan `'oct-49' → '10-49'`, "
        "konversi placeholder (`'-'`, `'?'`, `'tidak diisi'`, dll.) ke `NaN`, validasi rentang logis, ekstraksi tanggal, "
        "hapus fitur *leakage* (`sudah_ajukan_resign`) & ID (`id_peserta`, `kode_departemen_asal`), "
        "imputasi + *IQR clipping* + *StandardScaler* + *OneHotEncoder* (`min_frequency=10`), serta `class_weight='balanced'`."
    )

    st.subheader("Tabel Perbandingan Performa Model")
    summary_cols = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Balanced Accuracy", "Specificity"]
    st.dataframe(
        metrics_df[summary_cols].style.format({c: "{:.4f}" for c in summary_cols[1:]}).highlight_max(
            subset=summary_cols[1:], color="#c6efce"
        ),
        use_container_width=True,
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.subheader("Grafik Perbandingan Metrik")
        plot_df = metrics_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        plot_df.plot(kind="bar", ylim=(0, 1.05), ax=ax, width=0.78)
        ax.set_ylabel("Nilai Metrik")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=10)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_g2:
        st.subheader("Kurva ROC (Receiver Operating Characteristic)")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, (fpr_c, tpr_c, auc_v) in bundle["roc_dict"].items():
            ax.plot(fpr_c, tpr_c, lw=2, label=f"{name} (AUC = {auc_v:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random (AUC = 0.5000)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Perbandingan Kurva ROC")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Confusion Matrix Ketiga Model")
    cm_cols = st.columns(3)
    for col_box, (name, cm) in zip(cm_cols, bundle["cm_dict"].items()):
        with col_box:
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Tidak (0)", "Pindah (1)"],
                yticklabels=["Tidak (0)", "Pindah (1)"],
                ax=ax,
            )
            ax.set_title(name, fontweight="bold")
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Rincian Confusion Matrix (TN, FP, FN, TP)")
    st.dataframe(
        metrics_df[["Model", "TN", "FP", "FN", "TP", "Specificity", "Balanced Accuracy"]].style.format(
            {"Specificity": "{:.4f}", "Balanced Accuracy": "{:.4f}"}
        ),
        use_container_width=True,
    )

    st.subheader("Metrik Evaluasi per Kelas")
    st.dataframe(
        bundle["class_rep_df"].style.format(
            {"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}
        ).background_gradient(subset=["F1-Score"], cmap="YlGn", vmin=0, vmax=1),
        use_container_width=True,
    )


# =====================================================================
# HALAMAN 3: PREDIKSI PESERTA (INTERAKTIF)
# =====================================================================
elif menu == "🎯 Prediksi Peserta":
    st.subheader("Simulasi Prediksi Keinginan Pindah Kerja")
    st.write("Isi profil peserta pelatihan di bawah ini untuk memprediksi peluang keinginan pindah kerja.")

    selected_model_name = st.selectbox(
        "Pilih Model Utama:",
        metrics_df["Model"].tolist(),
        index=0,
    )

    ns = bundle["num_stats"]
    co = bundle["cat_options"]

    def default_opt(col, preferred=None):
        opts = co.get(col, [])
        if preferred in opts:
            return opts.index(preferred)
        return 0

    with st.form("form_prediksi"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1. Profil Demografis & Kota**")
            kode_kota = st.selectbox("Kode Kota", co.get("kode_kota", ["k103"]), index=default_opt("kode_kota", "k103"))
            indeks_kota = st.slider(
                "Indeks Pembangunan Kota",
                0.40, 1.00,
                float(round(ns["indeks_pembangunan_kota"]["median"], 2)),
                0.01,
            )
            jenis_kelamin = st.selectbox("Jenis Kelamin", co.get("jenis_kelamin", ["laki-laki", "perempuan"]))
            status_kuliah = st.selectbox("Status Kuliah", co.get("status_kuliah", ["tidak kuliah"]))
            pendidikan = st.selectbox("Pendidikan", co.get("pendidikan", ["s1"]), index=default_opt("pendidikan", "s1"))
            jurusan = st.selectbox("Jurusan", co.get("jurusan", ["stem"]), index=default_opt("jurusan", "stem"))
            sumber_info = st.selectbox("Sumber Info Pelatihan", co.get("sumber_info", ["linkedin"]))
            ekskul = st.selectbox("Kegiatan Ekstrakurikuler", co.get("kegiatan_ekstrakurikuler", ["tidak ada"]))

        with col2:
            st.markdown("**2. Pengalaman & Perusahaan**")
            pengalaman_relevan = st.selectbox("Pengalaman Relevan", co.get("pengalaman_relevan", ["ada", "tidak ada"]))
            lama_exp = st.selectbox(
                "Lama Pengalaman (Tahun)",
                sorted(co.get("lama_pengalaman_thn", ["5"]), key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x))),
            )
            jeda_pindah = st.selectbox("Jeda Pindah Kerja Sebelumnya (Thn)", co.get("jeda_pindah_kerja_thn", ["1"]))
            ukuran_perusahaan = st.selectbox("Ukuran Perusahaan", co.get("ukuran_perusahaan", ["50-99"]))
            tipe_perusahaan = st.selectbox("Tipe Perusahaan", co.get("tipe_perusahaan", ["swasta (pt)"]))
            linkedin = st.selectbox("Akses Lamaran LinkedIn", co.get("akses_lamaran_linkedin", ["tidak pernah"]))
            sertifikasi = st.selectbox("Sertifikasi IT", co.get("sertifikasi_it", ["tidak ada"]))

        with col3:
            st.markdown("**3. Pelatihan, Kepuasan & Kompensasi**")
            skor_kepuasan = st.slider(
                "Skor Kepuasan Kerja (0-100)",
                0.0, 100.0,
                float(round(ns["skor_kepuasan_kerja"]["median"], 1)),
                0.5,
            )
            kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji (%)",
                0.0, 50.0,
                float(round(ns["persentase_kenaikan_gaji"]["median"], 1)),
                0.5,
            )
            gaji_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rp)",
                min_value=0.0, max_value=100.0,
                value=float(round(ns["estimasi_gaji_bulanan_juta"]["median"], 2)),
                step=0.5,
            )
            jarak_km = st.slider(
                "Jarak Rumah ke Kantor (km)",
                0.0, 100.0,
                float(round(ns["jarak_rumah_ke_kantor_km"]["median"], 1)),
                1.0,
            )
            jam_pelatihan = st.number_input(
                "Jam Pelatihan",
                min_value=1.0, max_value=500.0,
                value=float(round(ns["jam_pelatihan"]["median"], 0)),
                step=1.0,
            )
            skor_tes = st.slider(
                "Skor Tes Awal (0-100)",
                0.0, 100.0,
                float(round(ns["skor_tes_awal"]["median"], 1)),
                0.5,
            )
            modul_selesai = st.number_input(
                "Jumlah Modul Selesai",
                min_value=0, max_value=50,
                value=int(round(ns["jumlah_modul_selesai"]["median"])),
                step=1,
            )
            tahun_daftar = st.selectbox("Tahun Daftar", [2023, 2024])
            bulan_daftar = st.slider("Bulan Daftar", 1, 12, 6)

        submitted = st.form_submit_button("🔍 Prediksi Sekarang", type="primary", use_container_width=True)

    if submitted:
        input_row = pd.DataFrame([{
            "kode_kota": kode_kota,
            "indeks_pembangunan_kota": indeks_kota,
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "pendidikan": pendidikan,
            "jurusan": jurusan,
            "lama_pengalaman_thn": lama_exp,
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "jeda_pindah_kerja_thn": jeda_pindah,
            "jam_pelatihan": jam_pelatihan,
            "sumber_info": sumber_info,
            "skor_tes_awal": skor_tes,
            "jumlah_modul_selesai": modul_selesai,
            "skor_kepuasan_kerja": skor_kepuasan,
            "persentase_kenaikan_gaji": kenaikan_gaji,
            "jarak_rumah_ke_kantor_km": jarak_km,
            "kegiatan_ekstrakurikuler": ekskul,
            "akses_lamaran_linkedin": linkedin,
            "estimasi_gaji_bulanan_juta": gaji_juta,
            "sertifikasi_it": sertifikasi,
            "tahun_daftar": tahun_daftar,
            "bulan_daftar": bulan_daftar,
        }])

        input_clean = clean_input_dataframe(input_row, bundle["expected_cols"], bundle["cat_cols"])
        mdl = bundle["models"][selected_model_name]
        pred = int(mdl.predict(input_clean)[0])
        prob = float(mdl.predict_proba(input_clean)[0][1])

        st.markdown("---")
        if pred == 1:
            st.markdown(
                f"""
                <div class="pred-box-high">
                    <h3 style="margin:0;color:#b31412;">⚠️ Risiko Tinggi: Peserta Diprediksi INGIN PINDAH KERJA (1)</h3>
                    <p style="margin:0.4rem 0 0 0;">Model <b>{selected_model_name}</b> memprediksi probabilitas pindah kerja sebesar <b>{prob*100:.1f}%</b>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="pred-box-low">
                    <h3 style="margin:0;color:#137333;">✅ Risiko Rendah: Peserta Diprediksi TIDAK INGIN PINDAH KERJA (0)</h3>
                    <p style="margin:0.4rem 0 0 0;">Model <b>{selected_model_name}</b> memprediksi probabilitas pindah kerja sebesar <b>{prob*100:.1f}%</b>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.progress(prob, text=f"Probabilitas Ingin Pindah Kerja: {prob*100:.1f}%")

        # Perbandingan prediksi ketiga model
        comp_rows = []
        for m_name in metrics_df["Model"].tolist():
            m_obj = bundle["models"][m_name]
            p_cls = int(m_obj.predict(input_clean)[0])
            p_val = float(m_obj.predict_proba(input_clean)[0][1])
            comp_rows.append({
                "Model": m_name,
                "Prediksi": "Ingin Pindah (1)" if p_cls == 1 else "Tidak Pindah (0)",
                "Probabilitas Pindah (%)": p_val * 100,
                "Probabilitas Bertahan (%)": (1 - p_val) * 100,
            })
        st.subheader("Perbandingan Prediksi Ketiga Model")
        st.dataframe(
            pd.DataFrame(comp_rows).style.format({
                "Probabilitas Pindah (%)": "{:.2f}%",
                "Probabilitas Bertahan (%)": "{:.2f}%",
            }),
            use_container_width=True,
        )

        # Catatan faktor risiko sederhana
        faktor = []
        if skor_kepuasan < 55:
            faktor.append("Skor kepuasan kerja tergolong rendah — pertimbangkan sesi 1-on-1 / evaluasi lingkungan kerja.")
        if kenaikan_gaji < 8:
            faktor.append("Persentase kenaikan gaji relatif kecil — tinjau kembali paket kompensasi/insentif.")
        if linkedin == "sering":
            faktor.append("Aktif mengakses lamaran LinkedIn — sinyal kuat peserta sedang mencari peluang baru.")
        if jarak_km > 40:
            faktor.append("Jarak rumah ke kantor cukup jauh — skema kerja fleksibel/hybrid bisa membantu retensi.")
        if faktor:
            st.subheader("Catatan Faktor yang Perlu Diperhatikan")
            for f_txt in faktor:
                st.write(f"- {f_txt}")


# =====================================================================
# HALAMAN 4: PREDIKSI BATCH (UPLOAD CSV)
# =====================================================================
else:
    st.subheader("Prediksi Massal (Batch) melalui Upload CSV")
    st.write(
        "Unggah file CSV dengan struktur kolom serupa `UAS_DS_BENGKOD.csv` "
        "(kolom target `ingin_pindah_kerja` dan `sudah_ajukan_resign` tidak wajib)."
    )

    batch_model_name = st.selectbox("Pilih Model untuk Prediksi Batch:", metrics_df["Model"].tolist(), index=0)
    uploaded = st.file_uploader("Upload File CSV", type=["csv"])

    # Contoh template CSV yang bisa diunduh
    sample_template = df_raw.drop(columns=[c for c in [TARGET_COL, "sudah_ajukan_resign"] if c in df_raw.columns]).head(20)
    st.download_button(
        "⬇️ Download Contoh Template CSV (20 baris)",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="template_peserta_bengkod.csv",
        mime="text/csv",
    )

    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        df_up_clean = clean_input_dataframe(df_up, bundle["expected_cols"], bundle["cat_cols"])
        mdl = bundle["models"][batch_model_name]

        preds = mdl.predict(df_up_clean)
        probs = mdl.predict_proba(df_up_clean)[:, 1]

        hasil_up = df_up.copy()
        hasil_up["prediksi_ingin_pindah"] = preds.astype(int)
        hasil_up["label_prediksi"] = np.where(preds == 1, "Ingin Pindah", "Tidak Pindah")
        hasil_up["probabilitas_pindah_pct"] = np.round(probs * 100, 2)

        n_up_pos = int((preds == 1).sum())
        n_up_neg = int((preds == 0).sum())
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Baris Diprediksi", f"{len(hasil_up):,}")
        k2.metric("Prediksi Ingin Pindah (1)", f"{n_up_pos:,}", f"{n_up_pos/max(len(hasil_up),1)*100:.1f}%")
        k3.metric("Prediksi Tidak Pindah (0)", f"{n_up_neg:,}")

        st.dataframe(hasil_up.head(100), use_container_width=True)
        st.download_button(
            "⬇️ Download Hasil Prediksi Lengkap (CSV)",
            data=hasil_up.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_pindah_kerja.csv",
            mime="text/csv",
            type="primary",
        )
