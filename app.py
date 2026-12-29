import os
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Konfigurasi aplikasi
# -----------------------------------------------------------------------------
DATASET_SLUG = "luthfimuthathohirin/indonesia-umkm-ecommerce-consumer-behavior-2026"
DATASET_URL = "https://www.kaggle.com/datasets/" + DATASET_SLUG
SUPPORTED_PATTERNS = ("*.csv", "*.xlsx", "*.xls", "*.json", "*.parquet")
ID_KEYWORDS = ("id", "kode", "nomor", "no_")
TARGET_KEYWORDS = (
    "total", "transaksi", "belanja", "spend", "amount", "revenue",
    "pendapatan", "harga", "nilai", "omzet"
)

st.set_page_config(
    page_title="Dashboard Perilaku Konsumen UMKM",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS ringan agar tampilan rapi dan tidak terlalu ramai.
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
    div[data-testid="stMetric"] {
        background: #F7F9FC; border: 1px solid #E6EAF0;
        padding: 14px 16px; border-radius: 12px;
    }
    .main-title {font-size: 2rem; font-weight: 750; margin-bottom: .1rem;}
    .sub-title {color: #64748b; margin-bottom: 1.2rem;}
    .small-note {font-size: .88rem; color: #64748b;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Fungsi data
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def download_dataset():
    """Unduh dataset publik Kaggle menggunakan KaggleHub."""
    import kagglehub
    return kagglehub.dataset_download(DATASET_SLUG)


def discover_data_files(folder):
    files = []
    for pattern in SUPPORTED_PATTERNS:
        files.extend(glob.glob(os.path.join(folder, "**", pattern), recursive=True))
    return sorted(set(files))


@st.cache_data(show_spinner=False)
def read_data_file(file_path):
    suffix = Path(file_path).suffix.lower()
    if suffix == ".csv":
        # Coba UTF-8 terlebih dahulu, lalu encoding umum jika diperlukan.
        try:
            return pd.read_csv(file_path)
        except UnicodeDecodeError:
            return pd.read_csv(file_path, encoding="latin-1")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    if suffix == ".json":
        return pd.read_json(file_path)
    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    raise ValueError(f"Format file tidak didukung: {suffix}")


def clean_dataframe(data):
    data = data.copy()
    data.columns = data.columns.astype(str).str.strip()
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].astype("string").str.strip()

    # Sama seperti notebook: konversi kolom teks yang sebagian besar berisi angka.
    for col in data.select_dtypes(include=["object", "string"]).columns:
        cleaned = (
            data[col].astype("string")
            .str.replace(r"[^0-9,.-]", "", regex=True)
            .str.replace(",", ".", regex=False)
        )
        converted = pd.to_numeric(cleaned, errors="coerce")
        if converted.notna().mean() >= 0.80 and converted.notna().sum() > 0:
            data[col] = converted

    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    return data, duplicate_count


def get_column_groups(data):
    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = data.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    id_cols = [
        c for c in data.columns
        if any(keyword in c.lower() for keyword in ID_KEYWORDS)
    ]
    numeric_analysis_cols = [c for c in numeric_cols if c not in id_cols]
    return numeric_cols, categorical_cols, id_cols, numeric_analysis_cols


def fmt_number(value, digits=2):
    if pd.isna(value):
        return "—"
    return f"{value:,.{digits}f}"


def pvalue_label(pvalue, alpha=0.05):
    return "Signifikan (tolak H₀)" if pvalue < alpha else "Tidak signifikan (belum cukup bukti menolak H₀)"


def choose_default_target(numeric_cols):
    candidates = [
        c for c in numeric_cols
        if any(keyword in c.lower() for keyword in TARGET_KEYWORDS)
    ]
    if candidates:
        return candidates[0]
    return numeric_cols[0] if numeric_cols else None


def render_page_header(title, description=None):
    st.markdown(f"## {title}")
    if description:
        st.caption(description)


# -----------------------------------------------------------------------------
# Sidebar dan proses pemuatan dataset
# -----------------------------------------------------------------------------
st.sidebar.title("📊 UMKM Consumer Analytics")
st.sidebar.caption("Analisis perilaku konsumen e-commerce UMKM Indonesia")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigasi",
    [
        "Beranda",
        "Data & Kualitas Data",
        "Statistik Deskriptif",
        "Statistik Inferensial",
        "Insight Utama",
        "Machine Learning",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("**Sumber dataset**")
st.sidebar.markdown(f"[Buka dataset di Kaggle]({DATASET_URL})")
st.sidebar.caption("Data diambil langsung melalui KaggleHub. Tidak perlu upload CSV.")

if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "dataset_path" not in st.session_state:
    st.session_state.dataset_path = None
if "df" not in st.session_state:
    st.session_state.df = None
if "selected_file" not in st.session_state:
    st.session_state.selected_file = None

with st.sidebar:
    st.markdown("### Dataset")
    load_clicked = st.button(
        "⟳ Ambil / Muat Ulang Dataset",
        use_container_width=True,
        type="primary",
    )

if load_clicked:
    try:
        with st.spinner("Mengambil dataset dari Kaggle..."):
            dataset_folder = download_dataset()
            available_files = discover_data_files(dataset_folder)
            if not available_files:
                raise FileNotFoundError(
                    "Tidak ditemukan file CSV, Excel, JSON, atau Parquet pada dataset."
                )
            selected_path = available_files[0]
            raw = read_data_file(selected_path)
            cleaned, duplicates = clean_dataframe(raw)
            st.session_state.dataset_path = dataset_folder
            st.session_state.available_files = available_files
            st.session_state.selected_file = selected_path
            st.session_state.raw_df = raw
            st.session_state.df = cleaned
            st.session_state.duplicate_count = duplicates
            st.session_state.data_loaded = True
            st.session_state.pop("ml_results", None)
        st.sidebar.success("Dataset berhasil dimuat.")
    except Exception as exc:
        st.session_state.data_loaded = False
        st.error("Dataset belum berhasil diambil dari Kaggle.")
        st.exception(exc)
        st.info(
            "Pastikan koneksi internet aktif dan akses dataset Kaggle tersedia. "
            "Bila Kaggle meminta autentikasi, siapkan Kaggle API Token pada "
            "lingkungan tempat aplikasi dijalankan."
        )

# Jika ada beberapa file, sediakan pemilih agar tabel yang dianalisis jelas.
if st.session_state.data_loaded and len(st.session_state.get("available_files", [])) > 1:
    file_options = st.session_state.available_files
    current = st.session_state.selected_file
    chosen = st.sidebar.selectbox(
        "Pilih file dataset",
        options=file_options,
        index=file_options.index(current) if current in file_options else 0,
        format_func=lambda x: os.path.relpath(x, st.session_state.dataset_path),
    )
    if chosen != st.session_state.selected_file:
        try:
            with st.spinner("Memuat file yang dipilih..."):
                raw = read_data_file(chosen)
                cleaned, duplicates = clean_dataframe(raw)
                st.session_state.selected_file = chosen
                st.session_state.raw_df = raw
                st.session_state.df = cleaned
                st.session_state.duplicate_count = duplicates
                st.session_state.pop("ml_results", None)
        except Exception as exc:
            st.error(f"Gagal membaca file: {exc}")


# -----------------------------------------------------------------------------
# Halaman awal jika data belum dimuat
# -----------------------------------------------------------------------------
if not st.session_state.data_loaded or st.session_state.df is None:
    st.markdown('<div class="main-title">Dashboard Perilaku Konsumen E-Commerce UMKM</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Indonesia · Dataset 2026 · Statistik dan Machine Learning</div>',
        unsafe_allow_html=True,
    )
    st.info("Klik tombol **Ambil / Muat Ulang Dataset** di sidebar untuk mengambil dataset langsung dari Kaggle.")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("### Apa yang tersedia di aplikasi ini?")
        st.markdown(
            """
            - Ringkasan jumlah data, variabel, dan kualitas data.
            - Statistik deskriptif A1–A8.
            - Statistik inferensial B1–B5.
            - Tiga insight berdasarkan data aktual.
            - Perbandingan Random Forest, HistGradientBoosting, dan Hybrid Ensemble.
            """
        )
    with right:
        st.markdown("### Dataset sumber")
        st.markdown(f"[Indonesia UMKM E-Commerce Consumer Behavior 2026]({DATASET_URL})")
        st.caption("Pengambilan data menggunakan pustaka kagglehub.")
    st.stop()


df = st.session_state.df
raw_df = st.session_state.raw_df
numeric_cols, categorical_cols, id_cols, numeric_analysis_cols = get_column_groups(df)

# -----------------------------------------------------------------------------
# Beranda
# -----------------------------------------------------------------------------
if page == "Beranda":
    st.markdown('<div class="main-title">Dashboard Perilaku Konsumen UMKM</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Ringkasan data e-commerce UMKM Indonesia</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Baris", f"{len(df):,}")
    m2.metric("Jumlah Kolom", f"{df.shape[1]:,}")
    m3.metric("Variabel Numerik", len(numeric_cols))
    m4.metric("Variabel Kategorikal", len(categorical_cols))

    st.markdown("### Pratinjau dataset")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("### Komposisi tipe variabel")
        type_df = pd.DataFrame({"Jenis": ["Numerik", "Kategorikal"], "Jumlah": [len(numeric_cols), len(categorical_cols)]})
        fig = px.pie(type_df, names="Jenis", values="Jumlah", hole=0.55)
        fig.update_layout(margin=dict(t=20, b=15, l=10, r=10), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("### Kualitas data")
        missing_total = int(df.isna().sum().sum())
        duplicate_total = int(st.session_state.get("duplicate_count", 0))
        quality_df = pd.DataFrame({
            "Indikator": ["Missing value", "Baris duplikat dihapus"],
            "Jumlah": [missing_total, duplicate_total],
        })
        st.dataframe(quality_df, use_container_width=True, hide_index=True)
        st.caption(f"File yang digunakan: {os.path.basename(st.session_state.selected_file)}")

    st.markdown("### Alur analisis")
    st.write("Data Kaggle → Pembersihan → Statistik Deskriptif → Statistik Inferensial → Insight → Machine Learning")

# -----------------------------------------------------------------------------
# Data & kualitas data
# -----------------------------------------------------------------------------
elif page == "Data & Kualitas Data":
    render_page_header("Data & Kualitas Data", "Pemeriksaan struktur, nilai kosong, duplikasi, dan tipe variabel.")
    st.caption(f"Sumber file: `{os.path.basename(st.session_state.selected_file)}`")

    a, b, c = st.columns(3)
    a.metric("Baris setelah pembersihan", f"{len(df):,}")
    b.metric("Kolom", df.shape[1])
    c.metric("Duplikat dihapus", f"{st.session_state.get('duplicate_count', 0):,}")

    tab1, tab2, tab3 = st.tabs(["Pratinjau Data", "Tipe Variabel", "Missing Value"])
    with tab1:
        row_limit = st.slider("Jumlah baris yang ditampilkan", 5, min(100, max(5, len(df))), min(20, max(5, len(df))))
        st.dataframe(df.head(row_limit), use_container_width=True, hide_index=True)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("Unduh data hasil pembersihan (CSV)", csv_bytes, "data_umkm_bersih.csv", "text/csv")
    with tab2:
        types_df = pd.DataFrame({"Kolom": df.columns, "Tipe Data": df.dtypes.astype(str).values,
                                 "Jumlah Nilai Unik": [df[c].nunique(dropna=True) for c in df.columns],
                                 "Missing": [int(df[c].isna().sum()) for c in df.columns]})
        st.dataframe(types_df, use_container_width=True, hide_index=True)
    with tab3:
        missing = df.isna().sum().sort_values(ascending=False)
        missing = missing[missing > 0]
        if missing.empty:
            st.success("Tidak ditemukan missing value pada data yang sudah dibersihkan.")
        else:
            miss_df = missing.rename_axis("Kolom").reset_index(name="Jumlah Missing")
            st.dataframe(miss_df, use_container_width=True, hide_index=True)
            fig = px.bar(miss_df, x="Kolom", y="Jumlah Missing", title="Jumlah Missing Value per Kolom")
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Statistik deskriptif A1-A8
# -----------------------------------------------------------------------------
elif page == "Statistik Deskriptif":
    render_page_header("Statistik Deskriptif", "Ringkasan data dan distribusi variabel (A1–A8).")
    st.markdown("#### A1. Ukuran dan struktur dataset")
    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Baris", f"{df.shape[0]:,}")
    x2.metric("Kolom", df.shape[1])
    x3.metric("Numerik", len(numeric_cols))
    x4.metric("Kategorikal", len(categorical_cols))

    st.divider()
    st.markdown("#### A2. Statistik ringkasan variabel numerik")
    if numeric_analysis_cols:
        st.dataframe(df[numeric_analysis_cols].describe().T, use_container_width=True)
    else:
        st.warning("Tidak ada kolom numerik yang dapat dianalisis.")

    st.divider()
    st.markdown("#### A3. Distribusi variabel numerik")
    if numeric_analysis_cols:
        selected_num = st.selectbox("Pilih variabel numerik", numeric_analysis_cols, key="desc_dist")
        values = df[selected_num].dropna()
        fig = px.histogram(values, x=selected_num, nbins=30, marginal="box", title=f"Distribusi {selected_num}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Tidak ada variabel numerik.")

    st.divider()
    st.markdown("#### A4. Frekuensi kategori")
    if categorical_cols:
        cat_frequency_col = st.selectbox("Pilih variabel kategorikal", categorical_cols, key="desc_freq")
        freq = df[cat_frequency_col].astype("string").fillna("(Kosong)").value_counts().head(15).rename_axis("Kategori").reset_index(name="Jumlah")
        st.dataframe(freq, use_container_width=True, hide_index=True)
        fig = px.bar(freq, x="Kategori", y="Jumlah", title=f"15 kategori terbanyak – {cat_frequency_col}")
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Tidak ada variabel kategorikal.")

    st.divider()
    st.markdown("#### A5. Perbandingan kategori")
    if categorical_cols and numeric_analysis_cols:
        col1, col2 = st.columns(2)
        with col1:
            cat_compare = st.selectbox("Variabel kategori", categorical_cols, key="desc_box_cat")
        with col2:
            num_compare = st.selectbox("Variabel numerik", numeric_analysis_cols, key="desc_box_num")
        plot_data = df[[cat_compare, num_compare]].dropna().copy()
        top_cats = plot_data[cat_compare].value_counts().head(10).index
        plot_data = plot_data[plot_data[cat_compare].isin(top_cats)]
        fig = px.box(plot_data, x=cat_compare, y=num_compare, points="outliers", title=f"{num_compare} berdasarkan {cat_compare}")
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Perlu minimal satu kolom kategorikal dan satu numerik.")

    st.divider()
    st.markdown("#### A6. Korelasi antarvariabel numerik")
    if len(numeric_analysis_cols) >= 2:
        corr = df[numeric_analysis_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Matriks Korelasi Variabel Numerik", aspect="auto")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(corr, use_container_width=True)
    else:
        st.info("Diperlukan minimal dua variabel numerik.")

    st.divider()
    st.markdown("#### A7. Missing value")
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        st.success("Tidak ditemukan missing value.")
    else:
        miss_df = missing.rename_axis("Kolom").reset_index(name="Jumlah")
        st.dataframe(miss_df, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(miss_df, x="Kolom", y="Jumlah", title="Missing Value"), use_container_width=True)

    st.divider()
    st.markdown("#### A8. Deteksi pencilan (outlier) dengan IQR")
    outlier_rows = []
    for col in numeric_analysis_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        outlier_rows.append({"Variabel": col, "Batas Bawah": lower, "Batas Atas": upper, "Jumlah Outlier": count})
    if outlier_rows:
        st.dataframe(pd.DataFrame(outlier_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Belum cukup data numerik untuk deteksi outlier.")

# -----------------------------------------------------------------------------
# Statistik inferensial B1-B5
# -----------------------------------------------------------------------------
elif page == "Statistik Inferensial":
    render_page_header("Statistik Inferensial", "Uji statistik dengan taraf signifikansi α = 0,05.")
    alpha = st.number_input("Taraf signifikansi (α)", min_value=0.001, max_value=0.20, value=0.05, step=0.005, format="%.3f")

    st.markdown("#### B1. Uji korelasi Pearson")
    if len(numeric_analysis_cols) >= 2:
        pearson_rows = []
        for i, c1 in enumerate(numeric_analysis_cols):
            for c2 in numeric_analysis_cols[i + 1:]:
                temp = df[[c1, c2]].dropna()
                if len(temp) >= 3 and temp[c1].nunique() > 1 and temp[c2].nunique() > 1:
                    r, p = stats.pearsonr(temp[c1], temp[c2])
                    pearson_rows.append({"Variabel 1": c1, "Variabel 2": c2, "Pearson r": r,
                                         "p-value": p, "Keputusan": pvalue_label(p, alpha)})
        if pearson_rows:
            pearson_df = pd.DataFrame(pearson_rows).sort_values("p-value")
            st.dataframe(pearson_df, use_container_width=True, hide_index=True)
        else:
            st.info("Data tidak memenuhi syarat uji Pearson.")
    else:
        st.info("Diperlukan minimal dua variabel numerik.")

    st.divider()
    st.markdown("#### B2. Uji t dua kelompok (Welch) dan B3. ANOVA satu arah")
    if categorical_cols and numeric_analysis_cols:
        col_a, col_b = st.columns(2)
        with col_a:
            test_cat = st.selectbox("Variabel kelompok", categorical_cols, key="inf_cat")
        with col_b:
            test_num = st.selectbox("Variabel numerik", numeric_analysis_cols, key="inf_num")
        valid = df[[test_cat, test_num]].dropna().copy()
        valid[test_cat] = valid[test_cat].astype(str)
        counts = valid[test_cat].value_counts()
        valid_groups = counts[counts >= 2]
        group_names = valid_groups.index.tolist()
        if len(group_names) >= 2:
            default_pair = group_names[:2]
            selected_pair = st.multiselect("Pilih tepat dua kelompok untuk uji t", group_names, default=default_pair)
            if len(selected_pair) == 2:
                group1 = valid.loc[valid[test_cat] == selected_pair[0], test_num].dropna()
                group2 = valid.loc[valid[test_cat] == selected_pair[1], test_num].dropna()
                t_stat, t_p = stats.ttest_ind(group1, group2, equal_var=False)
                st.write(f"Rata-rata {selected_pair[0]}: **{fmt_number(group1.mean())}** (n={len(group1)})")
                st.write(f"Rata-rata {selected_pair[1]}: **{fmt_number(group2.mean())}** (n={len(group2)})")
                st.write(f"t-statistic = `{t_stat:.4f}` · p-value = `{t_p:.6g}`")
                st.info(pvalue_label(t_p, alpha))
            else:
                st.caption("Pilih tepat dua kelompok untuk menjalankan uji t.")

            anova_groups = [valid.loc[valid[test_cat] == name, test_num].values for name in group_names]
            if len(anova_groups) >= 2:
                f_stat, anova_p = stats.f_oneway(*anova_groups)
                st.markdown("**Hasil ANOVA untuk seluruh kelompok yang memiliki minimal dua data**")
                st.write(f"F-statistic = `{f_stat:.4f}` · p-value = `{anova_p:.6g}`")
                st.info(pvalue_label(anova_p, alpha))
        else:
            st.info("Tidak tersedia dua kelompok dengan jumlah data minimal dua.")
    else:
        st.info("Perlu kolom kategorikal dan numerik.")

    st.divider()
    st.markdown("#### B4. Uji Chi-Square antarvariabel kategorikal")
    if len(categorical_cols) >= 2:
        c1, c2 = st.columns(2)
        with c1:
            chi_col1 = st.selectbox("Variabel kategorikal pertama", categorical_cols, key="chi1")
        with c2:
            alternatives = [c for c in categorical_cols if c != chi_col1]
            chi_col2 = st.selectbox("Variabel kategorikal kedua", alternatives, key="chi2")
        chi_data = df[[chi_col1, chi_col2]].dropna().astype(str)
        # Batasi pada 12 kategori teratas per variabel; kategori lainnya digabung.
        for col in [chi_col1, chi_col2]:
            top = chi_data[col].value_counts().head(12).index
            chi_data[col] = np.where(chi_data[col].isin(top), chi_data[col], "Lainnya")
        contingency = pd.crosstab(chi_data[chi_col1], chi_data[chi_col2])
        if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
            chi_stat, chi_p, dof, expected = stats.chi2_contingency(contingency)
            st.dataframe(contingency, use_container_width=True)
            st.write(f"Chi-square = `{chi_stat:.4f}` · df = `{dof}` · p-value = `{chi_p:.6g}`")
            st.info(pvalue_label(chi_p, alpha))
            if (expected < 5).any():
                st.warning("Sebagian frekuensi harapan di bawah 5. Interpretasi uji Chi-Square perlu hati-hati.")
        else:
            st.info("Kategori tidak mencukupi untuk uji Chi-Square.")
    else:
        st.info("Diperlukan minimal dua variabel kategorikal.")

    st.divider()
    st.markdown("#### B5. Interval kepercayaan 95% rata-rata")
    if numeric_analysis_cols:
        ci_col = st.selectbox("Pilih variabel numerik untuk interval kepercayaan", numeric_analysis_cols, key="ci_col")
        values = df[ci_col].dropna()
        if len(values) >= 2:
            mean = values.mean()
            sem = stats.sem(values)
            low, high = stats.t.interval(0.95, len(values) - 1, loc=mean, scale=sem)
            z1, z2, z3 = st.columns(3)
            z1.metric("Rata-rata", fmt_number(mean))
            z2.metric("Batas bawah 95%", fmt_number(low))
            z3.metric("Batas atas 95%", fmt_number(high))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[low, high], y=["Interval 95%", "Interval 95%"], mode="lines+markers", name="CI 95%"))
            fig.add_vline(x=mean, line_dash="dash", annotation_text="Mean")
            fig.update_layout(title=f"Interval Kepercayaan 95% – {ci_col}", xaxis_title=ci_col, yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Jumlah data tidak mencukupi.")
    else:
        st.info("Tidak ada variabel numerik.")

# -----------------------------------------------------------------------------
# Insight utama
# -----------------------------------------------------------------------------
elif page == "Insight Utama":
    render_page_header("Insight Utama", "Tiga ringkasan insight dihitung langsung dari data yang sedang dimuat.")
    insight_count = 0
    if numeric_analysis_cols:
        col = numeric_analysis_cols[0]
        st.markdown("### Insight 1 – Ringkasan variabel numerik")
        st.write(f"Rata-rata **{col}** adalah **{df[col].mean():,.2f}**, sedangkan mediannya **{df[col].median():,.2f}**.")
        insight_count += 1
        if len(numeric_analysis_cols) >= 2:
            corr = df[numeric_analysis_cols].corr(numeric_only=True)
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
            if not upper.empty:
                pair = upper.abs().idxmax()
                value = corr.loc[pair[0], pair[1]]
                st.markdown("### Insight 2 – Korelasi terkuat")
                st.write(f"Korelasi absolut terkuat ditemukan antara **{pair[0]}** dan **{pair[1]}**, dengan Pearson r = **{value:.3f}**.")
                insight_count += 1
    if categorical_cols:
        col = categorical_cols[0]
        top = df[col].astype("string").fillna("(Kosong)").value_counts().head(1)
        if not top.empty:
            st.markdown("### Insight 3 – Kategori paling banyak")
            st.write(f"Kategori terbanyak pada **{col}** adalah **{top.index[0]}**, sebanyak **{int(top.iloc[0]):,}** data.")
            insight_count += 1
    if insight_count == 0:
        st.warning("Kolom dataset belum mencukupi untuk membentuk insight otomatis.")
    st.caption("Insight ini bersifat deskriptif. Korelasi tidak otomatis menunjukkan hubungan sebab-akibat.")

# -----------------------------------------------------------------------------
# Machine Learning
# -----------------------------------------------------------------------------
elif page == "Machine Learning":
    render_page_header("Machine Learning", "Perbandingan Random Forest, HistGradientBoosting, dan Hybrid Ensemble.")
    st.warning("Pilih target yang benar-benar sesuai dengan tujuan prediksi. Kolom ID sebaiknya tidak digunakan sebagai fitur.")

    if not numeric_analysis_cols:
        st.error("Machine Learning regresi membutuhkan setidaknya satu kolom numerik sebagai target.")
    else:
        default_target = choose_default_target(numeric_analysis_cols)
        target = st.selectbox(
            "Pilih target prediksi (variabel numerik)", numeric_analysis_cols,
            index=numeric_analysis_cols.index(default_target) if default_target in numeric_analysis_cols else 0,
        )
        test_size_pct = st.slider("Proporsi data uji (%)", 10, 40, 20, 5)
        n_estimators = st.slider("Jumlah pohon Random Forest", 50, 400, 200, 50)
        max_iter = st.slider("Iterasi HistGradientBoosting", 50, 300, 150, 25)

        st.caption(f"Target terpilih: `{target}`. Fitur akan menggunakan kolom lain, kecuali kolom yang terdeteksi sebagai ID.")

        if st.button("▶ Jalankan Pelatihan dan Evaluasi", type="primary"):
            try:
                from sklearn.model_selection import train_test_split
                from sklearn.compose import ColumnTransformer
                from sklearn.pipeline import Pipeline
                from sklearn.preprocessing import OneHotEncoder, StandardScaler
                from sklearn.impute import SimpleImputer
                from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
                from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

                with st.spinner("Melatih model dan menghitung evaluasi..."):
                    ml_df = df.dropna(subset=[target]).copy()
                    feature_cols = [c for c in ml_df.columns if c != target and c not in id_cols]
                    X = ml_df[feature_cols]
                    y = ml_df[target]
                    feature_cols = [c for c in feature_cols if X[c].nunique(dropna=True) > 1]
                    X = X[feature_cols]

                    if len(X) < 10:
                        raise ValueError("Jumlah data valid terlalu sedikit untuk pembagian data latih dan uji.")
                    if y.nunique(dropna=True) < 2:
                        raise ValueError("Target hanya memiliki satu nilai unik.")
                    if not feature_cols:
                        raise ValueError("Tidak tersedia fitur prediktor setelah kolom ID dan kolom konstan dihapus.")

                    num_features = X.select_dtypes(include=np.number).columns.tolist()
                    cat_features = [c for c in X.columns if c not in num_features]

                    transformers = []
                    if num_features:
                        num_pipe = Pipeline(steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ])
                        transformers.append(("num", num_pipe, num_features))
                    if cat_features:
                        cat_pipe = Pipeline(steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2,
                                                      max_categories=30, sparse_output=False)),
                        ])
                        transformers.append(("cat", cat_pipe, cat_features))

                    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size_pct / 100, random_state=42
                    )

                    rf_model = Pipeline(steps=[
                        ("preprocessor", preprocessor),
                        ("model", RandomForestRegressor(
                            n_estimators=n_estimators, random_state=42, n_jobs=-1
                        )),
                    ])
                    hgb_model = Pipeline(steps=[
                        ("preprocessor", preprocessor),
                        ("model", HistGradientBoostingRegressor(
                            max_iter=max_iter, random_state=42
                        )),
                    ])

                    rf_model.fit(X_train, y_train)
                    hgb_model.fit(X_train, y_train)
                    pred_rf = rf_model.predict(X_test)
                    pred_hgb = hgb_model.predict(X_test)
                    pred_hybrid = (pred_rf + pred_hgb) / 2

                    def evaluate(name, actual, predicted):
                        return {
                            "Model": name,
                            "MAE": mean_absolute_error(actual, predicted),
                            "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
                            "R²": r2_score(actual, predicted),
                        }

                    results = pd.DataFrame([
                        evaluate("Random Forest", y_test, pred_rf),
                        evaluate("HistGradientBoosting", y_test, pred_hgb),
                        evaluate("Hybrid Ensemble", y_test, pred_hybrid),
                    ])
                    st.session_state.ml_results = {
                        "results": results,
                        "y_test": y_test.reset_index(drop=True),
                        "predictions": {
                            "Random Forest": pred_rf,
                            "HistGradientBoosting": pred_hgb,
                            "Hybrid Ensemble": pred_hybrid,
                        },
                        "features": feature_cols,
                        "target": target,
                        "train_size": len(X_train),
                        "test_size": len(X_test),
                    }
                st.success("Pelatihan dan evaluasi selesai.")
            except Exception as exc:
                st.error("Pelatihan model gagal dijalankan.")
                st.exception(exc)

        if "ml_results" in st.session_state and st.session_state.ml_results["target"] == target:
            ml = st.session_state.ml_results
            results = ml["results"]
            st.markdown("### Hasil evaluasi model")
            q1, q2, q3 = st.columns(3)
            q1.metric("Data latih", f"{ml['train_size']:,}")
            q2.metric("Data uji", f"{ml['test_size']:,}")
            q3.metric("Jumlah fitur", len(ml["features"]))
            st.dataframe(results.sort_values("RMSE"), use_container_width=True, hide_index=True)

            left, right = st.columns(2)
            with left:
                err_long = results.melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metrik", value_name="Nilai")
                fig = px.bar(err_long, x="Model", y="Nilai", color="Metrik", barmode="group", title="Perbandingan MAE dan RMSE")
                st.plotly_chart(fig, use_container_width=True)
            with right:
                fig = px.bar(results, x="Model", y="R²", title="Perbandingan Nilai R²")
                st.plotly_chart(fig, use_container_width=True)

            best_name = results.sort_values("RMSE").iloc[0]["Model"]
            best_pred = ml["predictions"][best_name]
            actual = ml["y_test"].to_numpy()
            fig = px.scatter(x=actual, y=best_pred, labels={"x": "Nilai Aktual", "y": "Nilai Prediksi"},
                             title=f"Aktual vs Prediksi – {best_name}")
            low = min(float(np.min(actual)), float(np.min(best_pred)))
            high = max(float(np.max(actual)), float(np.max(best_pred)))
            fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash"))
            st.plotly_chart(fig, use_container_width=True)
            st.success(f"Model dengan RMSE terendah pada percobaan ini: **{best_name}**.")
            st.caption("Hasil evaluasi berlaku untuk pembagian data latih/uji dan pengaturan model yang dipilih.")
            st.markdown("**Fitur yang digunakan:** " + ", ".join(f"`{c}`" for c in ml["features"]))
        elif "ml_results" in st.session_state:
            st.info("Target telah berubah. Jalankan ulang pelatihan untuk melihat hasil target yang dipilih.")

# Footer
st.divider()
st.caption("Dashboard dibuat menggunakan Streamlit · Sumber data: Kaggle – Indonesia UMKM E-Commerce Consumer Behavior 2026")
