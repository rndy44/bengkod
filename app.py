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
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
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
# KONFIGURASI HALAMAN & CUSTOM CSS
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
            background: linear-gradient(135deg, #0b3b66 0%, #1d70b8 60%, #2b8cbe 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: white;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 18px rgba(15, 76, 129, 0.16);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: white;
            letter-spacing: -0.01em;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            font-size: 0.98rem;
            opacity: 0.93;
        }
        .badge-pill {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.32);
            color: #ffffff;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 0.6rem;
            margin-right: 0.4rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #1d70b8;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.80rem;
            color: #64748b;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.15rem;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #0f766e;
            margin-top: 0.1rem;
        }
        .insight-banner {
            background: #f0f7ff;
            border: 1px solid #bfdbfe;
            border-left: 5px solid #1d70b8;
            border-radius: 10px;
            padding: 0.95rem 1.2rem;
            margin: 0.75rem 0 1.1rem 0;
            font-size: 0.93rem;
            color: #1e3a5f;
        }
        .pred-box-high {
            background: linear-gradient(90deg, #fef2f2 0%, #ffffff 100%);
            border: 1px solid #fecaca;
            border-left: 6px solid #dc2626;
            padding: 1.15rem 1.4rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        .pred-box-low {
            background: linear-gradient(90deg, #f0fdf4 0%, #ffffff 100%);
            border: 1px solid #bbf7d0;
            border-left: 6px solid #16a34a;
            padding: 1.15rem 1.4rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# KONSTANTA & HELPER PREPROCESSING (SINKRON DENGAN UAS_BENGKOD_RAN.ipynb)
# =====================================================================
TARGET_COL = "ingin_pindah_kerja"

PLACEHOLDER_VALUES = {
    "-", "--", "?", "", "na", "n/a", "null",
    "none", "unknown", "tidak diketahui", "tidak diisi",
}

ATURAN_KATEGORI_VALID = {
    "jenis_kelamin": {"laki-laki", "perempuan", "lainnya"},
    "pengalaman_relevan": {"ada", "tidak ada"},
    "status_kuliah": {"tidak kuliah", "kuliah penuh waktu", "kuliah paruh waktu"},
    "pendidikan": {"sd", "smp", "sma", "d3", "s1", "s2", "s3"},
    "tipe_perusahaan": {
        "swasta (pt)",
        "startup berpendanaan",
        "sektor publik",
        "startup tahap awal",
        "lsm",
        "lainnya",
    },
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


class IQRClipper(BaseEstimator, TransformerMixin):
    """Membatasi outlier numerik berdasarkan batas IQR yang dipelajari dari data latih."""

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

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(len(self.lower_bound_))], dtype=object)
        return np.asarray(input_features, dtype=object)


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


def render_kpi_card(col_obj, label: str, value: str, sub: str = "", accent: str = "#1d70b8"):
    col_obj.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Memuat dan membersihkan dataset...")
def load_and_clean_data(csv_path: str):
    df_raw = pd.read_csv(csv_path, on_bad_lines="skip")
    df_clean = df_raw.copy()

    # Audit kualitas awal sebelum pembersihan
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
            "Bermasalah (%)": round(tot / max(len(df_raw), 1) * 100, 2),
            "Nilai Unik": int(df_raw[col].nunique(dropna=True)),
        })
    audit_df = pd.DataFrame(audit_rows).sort_values("Total Bermasalah", ascending=False).reset_index(drop=True)

    # Validasi target & hapus duplikat sebelum split
    if TARGET_COL in df_clean.columns:
        df_clean[TARGET_COL] = pd.to_numeric(df_clean[TARGET_COL], errors="coerce")
        df_clean = df_clean[df_clean[TARGET_COL].isin([0, 1])].copy()
        df_clean[TARGET_COL] = df_clean[TARGET_COL].astype(int)
    n_dup = int(df_clean.duplicated().sum())
    df_clean = df_clean.drop_duplicates().copy()

    # Normalisasi string & konversi placeholder lengkap ke NaN
    for col in df_clean.select_dtypes(include=["object", "category", "string"]).columns:
        if col == TARGET_COL:
            continue
        df_clean[col] = df_clean[col].apply(
            lambda x: np.nan
            if (isinstance(x, str) and x.strip().casefold() in PLACEHOLDER_VALUES)
            else (x.strip().casefold() if isinstance(x, str) else x)
        )

    # Perbaikan anomali kategori & nilai nyasar
    if "ukuran_perusahaan" in df_clean.columns:
        df_clean["ukuran_perusahaan"] = df_clean["ukuran_perusahaan"].replace({"oct-49": "10-49"})
    for col, valid_set in ATURAN_KATEGORI_VALID.items():
        if col in df_clean.columns:
            mask_inv = df_clean[col].notna() & ~df_clean[col].isin(valid_set)
            df_clean.loc[mask_inv, col] = np.nan

    # Perbaikan skala 10x pada indeks_pembangunan_kota (misal 8.97 -> 0.897)
    if "indeks_pembangunan_kota" in df_clean.columns:
        idx_num = pd.to_numeric(df_clean["indeks_pembangunan_kota"], errors="coerce")
        mask_10 = (idx_num > 1) & (idx_num <= 10)
        df_clean.loc[mask_10, "indeks_pembangunan_kota"] = idx_num[mask_10] / 10.0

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

    # Ekstraksi fitur tanggal
    if "tanggal_daftar" in df_clean.columns:
        tgl = pd.to_datetime(df_clean["tanggal_daftar"], errors="coerce")
        df_clean["tahun_daftar"] = tgl.dt.year
        df_clean["bulan_daftar"] = tgl.dt.month
        df_clean = df_clean.drop(columns=["tanggal_daftar"])

    # Hapus kolom ID, leakage, & kardinalitas ekstrem
    drop_existing = [c for c in LEAKAGE_AND_ID_COLS if c in df_clean.columns]
    df_model = df_clean.drop(columns=drop_existing).copy()

    return df_raw, df_model, audit_df, n_dup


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
    for col, valid_set in ATURAN_KATEGORI_VALID.items():
        if col in df_p.columns:
            mask_inv = df_p[col].notna() & ~df_p[col].isin(valid_set)
            df_p.loc[mask_inv, col] = np.nan

    if "indeks_pembangunan_kota" in df_p.columns:
        idx_num = pd.to_numeric(df_p["indeks_pembangunan_kota"], errors="coerce")
        mask_10 = (idx_num > 1) & (idx_num <= 10)
        df_p.loc[mask_10, "indeks_pembangunan_kota"] = idx_num[mask_10] / 10.0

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


def find_val_threshold(pipe, X_tr, y_tr):
    """Mencari threshold optimal pemaksimal F1 pada validation split internal dari X_train (tanpa menyentuh X_test)."""
    X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
        X_tr, y_tr, test_size=0.20, random_state=42, stratify=y_tr
    )
    pipe.fit(X_sub_tr, y_sub_tr)
    val_probs = pipe.predict_proba(X_sub_val)[:, 1]
    thresholds = np.linspace(0.25, 0.70, 91)
    scores = [f1_score(y_sub_val, (val_probs >= t).astype(int), zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx]), thresholds, scores


@st.cache_resource(show_spinner="Melatih 3 model Machine Learning terbaik & optimasi threshold CV...")
def train_models(csv_path: str):
    _, df_model, _, _ = load_and_clean_data(csv_path)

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
                    ("imputer", SimpleImputer(strategy="constant", fill_value="tidak_diketahui")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    models = {
        "Voting Classifier Tuned": Pipeline([
            ("preprocessing", preprocessor),
            ("model", VotingClassifier(
                estimators=[
                    ("rf", RandomForestClassifier(
                        n_estimators=180,
                        min_samples_split=3,
                        min_samples_leaf=1,
                        max_features="sqrt",
                        random_state=42,
                        n_jobs=-1,
                    )),
                    ("et", ExtraTreesClassifier(
                        n_estimators=120,
                        min_samples_split=4,
                        min_samples_leaf=1,
                        random_state=42,
                        n_jobs=-1,
                    )),
                    ("hgb", HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=42,
                    )),
                ],
                voting="soft",
                weights=[4, 2, 1],
            )),
        ]),
        "Random Forest Tuned": Pipeline([
            ("preprocessing", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=200,
                min_samples_split=4,
                min_samples_leaf=1,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "Logistic Regression Tuned": Pipeline([
            ("preprocessing", preprocessor),
            ("model", LogisticRegression(
                C=0.1,
                solver="lbfgs",
                class_weight="balanced",
                random_state=42,
                max_iter=1000,
            )),
        ]),
    }

    metrics_rows = []
    cm_dict = {}
    roc_dict = {}
    threshold_dict = {}
    threshold_curves = {}
    class_rep_rows = []

    for name, pipe in models.items():
        opt_t, cv_f1, th_grid, th_scores = find_val_threshold(pipe, X_train, y_train)
        threshold_dict[name] = opt_t
        threshold_curves[name] = (th_grid, th_scores, opt_t, cv_f1)

        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= opt_t).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        auc = roc_auc_score(y_test, y_prob)

        metrics_rows.append({
            "Model": name,
            "Threshold": opt_t,
            "Val F1 (Train)": cv_f1,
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

    # Top 15 Feature Importance dari model terbaik (Random Forest atau sub-estimator RF)
    best_name = metrics_df.iloc[0]["Model"]
    best_pipe = models[best_name]
    feat_names = best_pipe.named_steps["preprocessing"].get_feature_names_out()
    inner_m = best_pipe.named_steps["model"]
    if hasattr(inner_m, "feature_importances_"):
        raw_imp = inner_m.feature_importances_
    elif hasattr(inner_m, "named_estimators_") and "rf" in inner_m.named_estimators_:
        raw_imp = inner_m.named_estimators_["rf"].feature_importances_
    else:
        raw_imp = np.abs(inner_m.coef_[0])

    top_features_df = (
        pd.DataFrame({"Fitur": feat_names, "Importance": raw_imp})
        .sort_values("Importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    top_features_df["Fitur"] = (
        top_features_df["Fitur"]
        .str.replace("numerik__", "", regex=False)
        .str.replace("kategorikal__", "", regex=False)
    )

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
        opts = X[col].fillna("tidak_diketahui").astype(str).value_counts().index.tolist()
        cat_options[col] = opts

    return {
        "models": models,
        "metrics_df": metrics_df,
        "cm_dict": cm_dict,
        "roc_dict": roc_dict,
        "threshold_dict": threshold_dict,
        "threshold_curves": threshold_curves,
        "class_rep_df": class_rep_df,
        "top_features_df": top_features_df,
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
        <p>UAS Bengkel Koding Data Science &bull; Pipeline Anti-Leakage, Optimasi Threshold CV &amp; Simulasi Prediksi Interaktif</p>
        <span class="badge-pill">Dataset: 25.000 Peserta</span>
        <span class="badge-pill">Metrik Utama: F1-Score</span>
        <span class="badge-pill">Missingness Signal Preserved</span>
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

df_raw, df_model, audit_df, n_dup = load_and_clean_data(csv_path)
bundle = train_models(csv_path)
metrics_df = bundle["metrics_df"]
best_row = metrics_df.iloc[0]
best_model_name = best_row["Model"]

with st.sidebar:
    st.markdown("### 🧭 Navigasi Dashboard")
    menu = st.radio(
        "Pilih Halaman",
        [
            "🏠 Overview & EDA",
            "🤖 Performa & Tabel Model",
            "🎯 Prediksi Peserta",
            "📂 Prediksi Batch (CSV)",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### 🏆 Model Terbaik")
    st.success(f"**{best_model_name}**")
    s1, s2 = st.columns(2)
    s1.metric("F1-Score", f"{best_row['F1-Score']:.4f}")
    s2.metric("ROC-AUC", f"{best_row['ROC-AUC']:.4f}")
    s3, s4 = st.columns(2)
    s3.metric("Accuracy", f"{best_row['Accuracy']:.4f}")
    s4.metric("Threshold", f"{best_row['Threshold']:.2f}")
    st.markdown("---")
    st.caption(
        f"**Data Mentah:** {len(df_raw):,} baris\n\n"
        f"**Data Bersih:** {len(df_model):,} baris (`{n_dup:,}` duplikat dihapus)\n\n"
        "**Anti-Leakage:** `id_peserta`, `sudah_ajukan_resign`, & `kode_departemen_asal` dihapus."
    )


# =====================================================================
# HALAMAN 1: OVERVIEW & EDA
# =====================================================================
if menu == "🏠 Overview & EDA":
    n_total = len(df_raw)
    n_pos = int((df_raw[TARGET_COL] == 1).sum())
    n_neg = int((df_raw[TARGET_COL] == 0).sum())
    pct_pos = n_pos / max(n_total, 1) * 100
    n_miss = int(df_raw.isna().sum().sum())
    n_ph = int(audit_df["Placeholder"].sum())
    n_rng = int(audit_df["Di Luar Rentang"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    render_kpi_card(c1, "Total Data Mentah", f"{n_total:,}", f"{len(df_model):,} unik bersih", "#0f4c81")
    render_kpi_card(c2, "Ingin Pindah (1)", f"{n_pos:,}", f"{pct_pos:.1f}% (Imbalance 2.98:1)", "#dc2626")
    render_kpi_card(c3, "Missing (NaN)", f"{n_miss:,}", "Tertinggi: tipe & ukuran", "#d97706")
    render_kpi_card(c4, "Placeholder", f"{n_ph:,}", "'-', '?', 'tidak diisi'", "#7c3aed")
    render_kpi_card(c5, "Di Luar Rentang", f"{n_rng:,}", "Jam negatif / skor >100", "#059669")

    st.markdown(
        """
        <div class="insight-banner">
            <b>Temuan Kunci EDA:</b> Rasio kelas tidak seimbang (<b>74.9% tidak pindah</b> vs <b>25.1% ingin pindah</b>).
            Selain itu, kekosongan data pada <code>ukuran_perusahaan</code> dan <code>tipe_perusahaan</code> justru berkorelasi kuat
            dengan keinginan pindah kerja (~<b>40%</b> vs ~17% pada yang terisi), sehingga mempertahankan status
            <code>tidak_diketahui</code> jauh lebih efektif daripada menimpanya dengan modus.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Distribusi Variabel Target")
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(
            ["Tidak Pindah (0)", "Ingin Pindah (1)"],
            [n_neg, n_pos],
            color=["#3b82f6", "#ef4444"],
            width=0.52,
        )
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 260,
                f"{int(b.get_height()):,}",
                ha="center",
                fontweight="bold",
            )
        ax.set_ylabel("Jumlah Peserta")
        ax.set_title(f"Rasio Ketidakseimbangan: {n_neg / max(n_pos, 1):.2f} : 1")
        ax.set_ylim(0, max(n_neg, n_pos) * 1.16)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_r:
        st.subheader("Top 10 Kolom dengan Masalah Nilai")
        top_issue = audit_df.head(10).sort_values("Total Bermasalah", ascending=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(top_issue["Kolom"], top_issue["Total Bermasalah"], color="#f59e0b")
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
        height=340,
    )

    st.markdown("---")
    tab_a, tab_b, tab_c = st.tabs([
        "📊 Tingkat Pindah per Kategori",
        "🔥 Korelasi & Statistik Numerik",
        "🧾 Preview Dataset",
    ])

    with tab_a:
        kat_pilihan = [c for c in bundle["cat_cols"] if df_model[c].nunique(dropna=True) <= 25]
        selected_kat = st.selectbox("Pilih Fitur Kategorikal:", kat_pilihan)
        ct_df = df_model[[selected_kat, TARGET_COL]].copy()
        ct_df[selected_kat] = ct_df[selected_kat].fillna("tidak_diketahui")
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
    render_kpi_card(m1, "Data Latih (80%)", f"{si['n_train']:,}", f"Positif: {si['n_pos_train']:,}", "#0f4c81")
    render_kpi_card(m2, "Data Uji (20%)", f"{si['n_test']:,}", f"Positif: {si['n_pos_test']:,}", "#1d70b8")
    render_kpi_card(m3, "Model Terbaik", best_model_name, f"Threshold: {best_row['Threshold']:.2f}", "#059669")
    render_kpi_card(m4, "F1-Score Tertinggi", f"{best_row['F1-Score']:.4f}", f"ROC-AUC: {best_row['ROC-AUC']:.4f}", "#7c3aed")

    st.markdown(
        """
        <div class="insight-banner">
            <b>Ringkasan Pipeline Revisi:</b> Validasi target &amp; hapus duplikat sebelum split &rarr; normalisasi teks +
            konversi semua placeholder (<code>'-'</code>, <code>'?'</code>, <code>'tidak diisi'</code>) ke <code>NaN</code> &rarr;
            perbaikan anomali (<code>'oct-49' &rarr; '10-49'</code> &amp; skala 10&times; <code>indeks_pembangunan_kota</code>) &rarr;
            hapus <code>id_peserta</code>, <code>sudah_ajukan_resign</code> (<i>leakage</i>), dan <code>kode_departemen_asal</code> &rarr;
            imputasi <code>'tidak_diketahui'</code> + <code>IQRClipper</code> + <code>StandardScaler</code> + <code>OneHotEncoder</code> &rarr;
            optimasi threshold berbasis validasi internal data latih.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Tabel Perbandingan Performa Model")
    summary_cols = [
        "Model", "Threshold", "Val F1 (Train)",
        "Accuracy", "Precision", "Recall", "F1-Score",
        "ROC-AUC", "Balanced Accuracy", "Specificity",
    ]
    fmt_dict = {c: "{:.4f}" for c in summary_cols[2:]}
    fmt_dict["Threshold"] = "{:.2f}"
    st.dataframe(
        metrics_df[summary_cols].style.format(fmt_dict).highlight_max(
            subset=summary_cols[3:], color="#c6efce"
        ),
        use_container_width=True,
    )

    t1, t2, t3, t4 = st.tabs([
        "📈 Metrik & Kurva ROC",
        "🟦 Confusion Matrix",
        "🎯 Threshold CV & Feature Importance",
        "📋 Classification Report per Kelas",
    ])

    with t1:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            plot_df = metrics_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
            fig, ax = plt.subplots(figsize=(7, 4.6))
            plot_df.plot(kind="bar", ylim=(0, 1.06), ax=ax, width=0.78)
            ax.set_title("Perbandingan Metrik Evaluasi", fontweight="bold")
            ax.set_ylabel("Nilai Metrik")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=10)
            ax.legend(loc="lower right", fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_g2:
            fig, ax = plt.subplots(figsize=(7, 4.6))
            for name, (fpr_c, tpr_c, auc_v) in bundle["roc_dict"].items():
                ax.plot(fpr_c, tpr_c, lw=2.2, label=f"{name} (AUC = {auc_v:.4f})")
            ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random (AUC = 0.5000)")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("Kurva ROC (Receiver Operating Characteristic)", fontweight="bold")
            ax.legend(loc="lower right")
            ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with t2:
        cm_cols = st.columns(3)
        for col_box, (name, cm) in zip(cm_cols, bundle["cm_dict"].items()):
            with col_box:
                fig, ax = plt.subplots(figsize=(4.4, 3.8))
                sns.heatmap(
                    cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Tidak (0)", "Pindah (1)"],
                    yticklabels=["Tidak (0)", "Pindah (1)"],
                    ax=ax,
                )
                ax.set_title(f"{name}\n(Threshold = {bundle['threshold_dict'][name]:.2f})", fontweight="bold")
                ax.set_xlabel("Prediksi")
                ax.set_ylabel("Aktual")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        st.dataframe(
            metrics_df[["Model", "TN", "FP", "FN", "TP", "Specificity", "Balanced Accuracy"]].style.format(
                {"Specificity": "{:.4f}", "Balanced Accuracy": "{:.4f}"}
            ),
            use_container_width=True,
        )

    with t3:
        col_th, col_fi = st.columns(2)
        with col_th:
            st.subheader("Kurva Optimasi Threshold (Validasi Internal Train)")
            fig, ax = plt.subplots(figsize=(7, 4.8))
            for name, (th_grid, th_scores, opt_t, oof_f1) in bundle["threshold_curves"].items():
                ax.plot(th_grid, th_scores, lw=2.2, label=f"{name} (t={opt_t:.2f}, Val={oof_f1:.4f})")
                ax.scatter([opt_t], [oof_f1], s=55, zorder=5)
            ax.axvline(0.50, color="gray", linestyle=":", label="Default (0.50)")
            ax.set_xlabel("Decision Threshold")
            ax.set_ylabel("Validation F1-Score")
            ax.set_title("Pemilihan Threshold Optimal di Data Latih", fontweight="bold")
            ax.legend(loc="lower center", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_fi:
            st.subheader(f"Top 15 Fitur Paling Berpengaruh ({best_model_name})")
            tf_df = bundle["top_features_df"]
            fig, ax = plt.subplots(figsize=(7, 4.8))
            ax.barh(tf_df["Fitur"][::-1], tf_df["Importance"][::-1], color="#1d70b8")
            ax.set_xlabel("Importance Score")
            ax.set_title("Kontribusi Fitur Teratas", fontweight="bold")
            for i, v in enumerate(tf_df["Importance"][::-1].values):
                ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with t4:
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
    st.write("Isi profil peserta pelatihan di bawah ini untuk memprediksi kecenderungan pindah kerja menggunakan threshold optimal CV.")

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

        submitted = st.form_submit_button("🔍 Analisis & Prediksi Sekarang", type="primary", use_container_width=True)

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
        for col in bundle["cat_cols"]:
            input_clean[col] = input_clean[col].replace({"tidak_diketahui": np.nan})

        mdl = bundle["models"][selected_model_name]
        th = bundle["threshold_dict"][selected_model_name]
        prob = float(mdl.predict_proba(input_clean)[0][1])
        pred = int(prob >= th)

        st.markdown("---")
        if pred == 1:
            st.markdown(
                f"""
                <div class="pred-box-high">
                    <h3 style="margin:0;color:#b91c1c;">⚠️ Risiko Tinggi: Peserta Diprediksi INGIN PINDAH KERJA (1)</h3>
                    <p style="margin:0.4rem 0 0 0;">Model <b>{selected_model_name}</b> memprediksi probabilitas pindah kerja <b>{prob*100:.1f}%</b> (&ge; threshold optimal {th*100:.0f}%).</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="pred-box-low">
                    <h3 style="margin:0;color:#15803d;">✅ Risiko Rendah: Peserta Diprediksi TIDAK INGIN PINDAH KERJA (0)</h3>
                    <p style="margin:0.4rem 0 0 0;">Model <b>{selected_model_name}</b> memprediksi probabilitas pindah kerja <b>{prob*100:.1f}%</b> (&lt; threshold optimal {th*100:.0f}%).</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.progress(prob, text=f"Probabilitas Ingin Pindah Kerja: {prob*100:.1f}% (Batas Threshold: {th*100:.0f}%)")

        comp_rows = []
        for m_name in metrics_df["Model"].tolist():
            m_obj = bundle["models"][m_name]
            m_th = bundle["threshold_dict"][m_name]
            p_val = float(m_obj.predict_proba(input_clean)[0][1])
            p_cls = int(p_val >= m_th)
            comp_rows.append({
                "Model": m_name,
                "Threshold CV": m_th,
                "Prediksi": "Ingin Pindah (1)" if p_cls == 1 else "Tidak Pindah (0)",
                "Probabilitas Pindah (%)": p_val * 100,
                "Probabilitas Bertahan (%)": (1 - p_val) * 100,
            })
        st.subheader("Perbandingan Prediksi Ketiga Model")
        st.dataframe(
            pd.DataFrame(comp_rows).style.format({
                "Threshold CV": "{:.2f}",
                "Probabilitas Pindah (%)": "{:.2f}%",
                "Probabilitas Bertahan (%)": "{:.2f}%",
            }),
            use_container_width=True,
        )

        faktor = []
        if skor_kepuasan < 55:
            faktor.append("Skor kepuasan kerja tergolong rendah (<55) — faktor pendorong utama keinginan pindah.")
        if kenaikan_gaji < 8:
            faktor.append("Persentase kenaikan gaji relatif kecil (<8%) — berisiko menurunkan retensi.")
        if linkedin == "sering":
            faktor.append("Aktif mengakses lamaran LinkedIn (`sering`) — sinyal kuat peserta sedang mencari peluang baru.")
        if ukuran_perusahaan == "tidak_diketahui" or tipe_perusahaan == "tidak_diketahui":
            faktor.append("Informasi perusahaan kosong (`tidak_diketahui`) — kelompok ini secara historis memiliki tingkat pindah kerja ~40%.")
        if jarak_km > 40:
            faktor.append("Jarak rumah ke kantor cukup jauh (>40 km) — pertimbangkan fleksibilitas kerja.")
        if faktor:
            st.subheader("Catatan Faktor Pendorong Risiko")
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

    sample_template = df_raw.drop(columns=[c for c in [TARGET_COL, "sudah_ajukan_resign"] if c in df_raw.columns]).head(20)
    st.download_button(
        "⬇️ Download Contoh Template CSV (20 baris)",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="template_peserta_bengkod.csv",
        mime="text/csv",
    )

    if uploaded is not None:
        df_up = pd.read_csv(uploaded, on_bad_lines="skip")
        df_up_clean = clean_input_dataframe(df_up, bundle["expected_cols"], bundle["cat_cols"])
        mdl = bundle["models"][batch_model_name]
        th = bundle["threshold_dict"][batch_model_name]

        probs = mdl.predict_proba(df_up_clean)[:, 1]
        preds = (probs >= th).astype(int)

        hasil_up = df_up.copy()
        hasil_up["prediksi_ingin_pindah"] = preds
        hasil_up["label_prediksi"] = np.where(preds == 1, "Ingin Pindah", "Tidak Pindah")
        hasil_up["probabilitas_pindah_pct"] = np.round(probs * 100, 2)

        n_up_pos = int((preds == 1).sum())
        n_up_neg = int((preds == 0).sum())
        k1, k2, k3 = st.columns(3)
        render_kpi_card(k1, "Total Diprediksi", f"{len(hasil_up):,}", f"Model: {batch_model_name}", "#0f4c81")
        render_kpi_card(k2, "Prediksi Ingin Pindah (1)", f"{n_up_pos:,}", f"{n_up_pos/max(len(hasil_up),1)*100:.1f}%", "#dc2626")
        render_kpi_card(k3, "Prediksi Tidak Pindah (0)", f"{n_up_neg:,}", f"Threshold: {th:.2f}", "#16a34a")

        st.dataframe(hasil_up.head(100), use_container_width=True)
        st.download_button(
            "⬇️ Download Hasil Prediksi Lengkap (CSV)",
            data=hasil_up.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_pindah_kerja.csv",
            mime="text/csv",
            type="primary",
        )
