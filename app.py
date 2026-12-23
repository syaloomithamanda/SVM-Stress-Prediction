import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

st.set_page_config(
    page_title="Prediksi Tingkat Stres UNSRAT",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------
# Presentation layer — UI only
# -----------------------------
st.markdown(
    """
    <style>
    :root {
        --ink: #F4F8FB;          /* Warna teks utama (putih cerah kebiruan) */
        --muted: #94A3B8;        /* Warna teks sekunder (abu-abu terang) */
        --navy: #38BDF8;         /* Warna aksen biru terang/cyan untuk kontras */
        --teal: #0EA5E9;         /* Warna aksen garis bawah aktif */
        --line: #1E293B;         /* Warna border/garis pembatas */
        --surface: #0F172A;      /* Warna background kartu/metrik (biru dongker sangat gelap) */
        --soft: #1E293B;         /* Warna komponen hover/sekunder */
    }

    .stApp { 
        background: linear-gradient(180deg, #0A192F 0%, #020C1B 340px); /* Kombinasi Biru & Hitam (Dark) */
        color: var(--ink); 
    }
        
    [data-testid="stHeader"] { 
        background: rgba(2, 12, 27, 0.85); /* Header transparan mengikuti background gelap */
    }
    
    .block-container {
        max-width: 1480px;
        padding-top: 1.7rem;
        padding-bottom: 3rem;
    }
    
    h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.025em; }
    h1 { font-weight: 800 !important; }
    h2, h3 { font-weight: 730 !important; }
    p, label, [data-testid="stMarkdownContainer"] { color: var(--ink); line-height: 1.62; }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #020C1B 0%, #0A192F 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #F1F6FC; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #D6E2F0; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.1); }
    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
    }

    .hero-panel {
        position: relative;
        overflow: hidden;
        padding: 1.65rem 1.8rem;
        margin: 0.2rem 0 1.35rem 0;
        border-radius: 22px;
        color: #FFFFFF;
        background: linear-gradient(120deg, #0F2B48 0%, #0A192F 65%, #0B6B79 100%);
        box-shadow: 0 16px 34px rgba(0,0,0,0.4);
        border: 1px solid rgba(255,255,255,0.05);
    }
    .hero-panel:after {
        content: "";
        position: absolute;
        width: 240px; height: 240px;
        right: -65px; top: -115px;
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,0.02), 0 0 0 58px rgba(255,255,255,0.01);
    }
    .hero-eyebrow {
        color: #38BDF8;
        text-transform: uppercase;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        position: relative; z-index: 1;
        font-size: clamp(1.65rem, 2.7vw, 2.45rem);
        font-weight: 850;
        line-height: 1.16;
        letter-spacing: -0.04em;
        margin: 0 0 0.55rem 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        position: relative; z-index: 1;
        font-size: 1rem;
        max-width: 850px;
        color: #E2E8F0;
        margin: 0;
    }
    .hero-tags { display:flex; gap:0.5rem; flex-wrap:wrap; margin-top:1.1rem; position:relative; z-index:1; }
    .hero-tag {
        display:inline-block; padding:0.28rem 0.65rem; border-radius:999px;
        border:1px solid rgba(255,255,255,0.15); background:rgba(255,255,255,0.05);
        color:#F4FBFF; font-size:0.76rem; font-weight:650;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1rem 1.05rem;
        box-shadow: 0 5px 16px rgba(0,0,0,0.2);
        min-height: 112px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: 0.88rem; font-weight: 650; }
    [data-testid="stMetricValue"] { color: var(--navy); font-weight: 800; }
    [data-testid="stMetricDelta"] { font-size: 0.82rem; }

    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.35rem;
        border-bottom: 1px solid var(--line);
        padding: 0.25rem 0.25rem 0;
    }
    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 11px 11px 0 0;
        padding: 0.75rem 0.95rem;
        font-weight: 680;
        color: var(--muted);
        background: transparent;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--navy);
        background: var(--surface);
        border-bottom: 3px solid var(--teal);
    }
    [data-testid="stTabsContent"] { padding-top: 1.25rem; }

    .stButton > button, .stDownloadButton > button {
        border-radius: 11px;
        font-weight: 700;
        min-height: 2.7rem;
        transition: transform 120ms ease, box-shadow 120ms ease;
    }
    .stButton > button[kind="primary"] {
        border: 0;
        background: linear-gradient(100deg, #0EA5E9 0%, #0369A1 100%);
        color: white;
        box-shadow: 0 6px 14px rgba(0,0,0,0.3);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 7px 17px rgba(0,0,0,0.4);
        background: var(--soft);
    }
    
    /* Penyesuaian Input Box & Dropdown agar serasi dengan Dark Mode */
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-radius: 10px;
        background-color: var(--surface) !important;
        color: var(--ink) !important;
        border-color: var(--line) !important;
    }
    
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
        background-color: var(--surface);
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stPlotlyChart"], [data-testid="stImage"] {
        border-radius: 14px;
        background-color: transparent;
    }
    hr { border-color: var(--line); }
    .app-footer {
        padding: 0.9rem 0 0.2rem;
        color: var(--muted);
        font-size: 0.8rem;
        text-align: center;
    }
    @media (max-width: 768px) {
        .block-container { padding: 1rem 0.8rem 2rem; }
        .hero-panel { padding: 1.25rem; border-radius: 16px; }
        [data-testid="stTabs"] [role="tablist"] { gap: 0.1rem; }
        [data-testid="stTabs"] button[role="tab"] { padding: 0.55rem 0.65rem; font-size: 0.82rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

EXPECTED_FEATURES = ["PASS", "PSQI"]
STRESS_CLASSES = ["Rendah", "Sedang", "Tinggi"]
STRESS_COLORS = {"Rendah": "#22C55E", "Sedang": "#F59E0B", "Tinggi": "#EF4444"}
STRESS_ICONS = {"Rendah": "🟢", "Sedang": "🟡", "Tinggi": "🔴"}

# -----------------------------
# Data & model
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("svm_model_final.joblib")
    feature_names = joblib.load("feature_names.joblib")
    class_names = joblib.load("class_names.joblib")

    background = pd.read_csv("shap_background.csv")
    background = background[EXPECTED_FEATURES]

    return model, feature_names, class_names, background


try:
    model, feature_names, class_names, background = load_model()
except Exception as e:
    st.error("Model atau artefak SHAP tidak dapat dimuat.")
    st.write("Pastikan file berikut tersedia di repository:")
    st.code(
        "svm_model_final.joblib\n"
        "feature_names.joblib\n"
        "class_names.joblib\n"
        "shap_background.csv"
    )
    st.exception(e)
    st.stop()


if list(feature_names) != EXPECTED_FEATURES:
    st.error(f"Fitur model tidak sesuai: {feature_names}")
    st.stop()

if list(class_names) != list(model.classes_):
    st.error(
        "Urutan kelas pada class_names.joblib tidak sesuai "
        "dengan kelas model."
    )
    st.stop()


@st.cache_resource
def create_shap_explainer():
    """Buat explainer untuk output decision_function model SVM final."""
    def predict_decision(data):
        if isinstance(data, pd.DataFrame):
            frame = data.loc[:, EXPECTED_FEATURES]
        else:
            frame = pd.DataFrame(data, columns=EXPECTED_FEATURES)
        return model.decision_function(frame)

    return shap.KernelExplainer(
        predict_decision,
        background.loc[:, EXPECTED_FEATURES]
    )

PSS_RANGES = {"Rendah": "0–13", "Sedang": "14–26", "Tinggi": "27–40"}


@st.cache_resource
def load_prob_model():
    """Model pendamping (kalibrasi sigmoid) untuk menampilkan persentase tiap kelas.

    Estimator dasarnya identik dengan model SVM final, sehingga kelas dengan
    probabilitas tertinggi sama dengan kelas hasil model.predict(). Jika berkas
    tidak ada, aplikasi tetap berjalan tanpa tampilan persentase.
    """
    try:
        prob = joblib.load("svm_probabilitas.joblib")
        if list(prob.classes_) != list(model.classes_):
            return None
        return prob
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def region_grid():
    """Wilayah keputusan SVM pada rentang teoretis PASS 18–90 dan PSQI 0–21."""
    gx = np.linspace(18, 90, 288)
    gy = np.linspace(0, 21, 210)
    xx, yy = np.meshgrid(gx, gy)
    grid = pd.DataFrame({"PASS": xx.ravel(), "PSQI": yy.ravel()})
    kode = {c: i for i, c in enumerate(STRESS_CLASSES)}
    z = pd.Series(model.predict(grid)).map(kode).to_numpy().reshape(xx.shape)
    return xx, yy, z


def show_probability(input_data, prediction):
    """Tampilkan estimasi probabilitas (%) tiap kelas untuk satu input."""
    prob_model = load_prob_model()
    st.subheader("Estimasi Probabilitas Kelas")
    if prob_model is None:
        st.info("Berkas svm_probabilitas.joblib tidak tersedia, sehingga persentase probabilitas tidak ditampilkan.")
        return
    proba = prob_model.predict_proba(input_data)[0]
    prob_pct = pd.Series(proba * 100, index=list(prob_model.classes_)).reindex(STRESS_CLASSES)
    cols = st.columns(3)
    for col, cat in zip(cols, STRESS_CLASSES):
        with col:
            st.metric(f"{STRESS_ICONS[cat]} {cat}", f"{prob_pct[cat]:.1f}%")
    fig = px.bar(
        x=STRESS_CLASSES, y=[float(prob_pct[c]) for c in STRESS_CLASSES],
        color=STRESS_CLASSES, color_discrete_map=STRESS_COLORS,
        labels={"x": "Kategori", "y": "Probabilitas (%)"},
        text=[f"{prob_pct[c]:.1f}%" for c in STRESS_CLASSES],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, height=300, yaxis_range=[0, 105],
                      margin=dict(l=20, r=20, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    if str(prob_pct.idxmax()) != str(prediction):
        st.warning("Kelas dengan probabilitas tertinggi berbeda dari kelas hasil model SVM. Kelas yang dilaporkan tetap hasil model SVM.")
    note = ""
    try:
        with open("metrik_model.json", "r", encoding="utf-8") as f:
            cal = json.load(f).get("kalibrasi_probabilitas", {})
        if cal:
            note = (
                f" Pada 45 data uji, probabilitas tertinggi rata-rata {cal['rata2_prob_tertinggi_benar'] * 100:.0f}% "
                f"untuk prediksi benar dan {cal['rata2_prob_tertinggi_salah'] * 100:.0f}% untuk prediksi salah, "
                "sehingga persentase tidak dapat dipakai sebagai jaminan ketepatan."
            )
    except Exception:
        pass
    st.caption(
        "Persentase adalah estimasi dari model pendamping hasil kalibrasi sigmoid (Platt) yang dilatih pada data latih; "
        "bukan keluaran SHAP dan bukan jaminan peluang sebenarnya. Kategori yang dilaporkan tetap hasil model SVM "
        "(kelas dengan probabilitas tertinggi selalu sama pada data penelitian)." + note
    )


def show_decision_regions(pass_value, psqi_value, prediction):
    """Tampilkan wilayah kelas SVM beserta posisi input pengguna dan data penelitian."""
    xx, yy, z = region_grid()
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=[STRESS_COLORS[c] for c in STRESS_CLASSES], alpha=0.30)
    ax.contour(xx, yy, z, levels=[0.5, 1.5], colors="black", linewidths=0.8)
    for cat in STRESS_CLASSES:
        sub = df[df["Tingkat_Stres"] == cat]
        ax.scatter(sub["PASS"], sub["PSQI"], s=12, c=STRESS_COLORS[cat],
                   edgecolors="white", linewidths=0.3, alpha=0.85, label=f"Responden {cat}")
    ax.scatter([pass_value], [psqi_value], s=260, marker="*", c="black",
               edgecolors="white", linewidths=1.2, label="Input Anda", zorder=5)
    ax.set_xlabel("Skor PASS")
    ax.set_ylabel("Skor PSQI")
    ax.set_title(f"Posisi input pada wilayah keputusan SVM: {prediction}")
    ax.legend(fontsize=7, loc="upper left", frameon=True)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(
        "Wilayah berwarna adalah kelas yang diputuskan model pada kombinasi skor PASS–PSQI; titik adalah responden penelitian "
        "(tanpa identitas). Di luar sebaran data penelitian, batas hanya ekstrapolasi model."
    )


# -----------------------------
# Memuat dataset seluruh responden
# -----------------------------
try:
    df = pd.read_csv("skor_responden_app.csv")

    required_columns = [
        "PASS",
        "PSQI",
        "Tingkat_Stres",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        st.error(
            f"Kolom wajib tidak ditemukan: {missing_columns}"
        )
        st.stop()

    # Pastikan skor fitur dapat dibaca sebagai angka.
    df["PASS"] = pd.to_numeric(
        df["PASS"], errors="raise"
    )
    df["PSQI"] = pd.to_numeric(
        df["PSQI"], errors="raise"
    )

    # Selalu hitung ulang prediksi batch menggunakan model final dari Colab.
    # Ini mencegah kolom Prediksi_Batch lama di CSV menampilkan hasil model berbeda.
    df["Prediksi_Batch"] = model.predict(df[EXPECTED_FEATURES])

except FileNotFoundError:
    st.error(
        "File skor_responden_app.csv tidak ditemukan. "
        "Unggah file tersebut ke root repository GitHub."
    )
    st.stop()

except Exception as e:
    st.error("Terjadi kesalahan saat memuat dataset.")
    st.exception(e)
    st.stop()

# Agregat jumlah per fakultas dan kategori (bukan data per responden)
try:
    fakultas_df = pd.read_csv("agregat_fakultas.csv")
    if not {"Fakultas", *STRESS_CLASSES}.issubset(fakultas_df.columns):
        fakultas_df = None
except FileNotFoundError:
    fakultas_df = None

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.title("🧠 Support Vector Machine Stress Prediction")
    st.caption("Website penelitian - UNSRAT")
    st.divider()

    st.subheader("⚙️ Konfigurasi Model")
    st.write("**Algoritma:** SVM")
    st.write("**Kernel:** RBF")
    st.write("**Fitur:** PASS + PSQI")
    try:
        with open("metrik_model.json", "r", encoding="utf-8") as f:
            experiment_info = json.load(f)
        best_params = experiment_info.get("best_params", {})
        st.write(f"**C:** {best_params.get('svc__C', 'Tidak tersedia')}")
        st.write(f"**Gamma:** {best_params.get('svc__gamma', 'Tidak tersedia')}")
        st.write(f"**Class weight:** {best_params.get('svc__class_weight', 'Tidak tersedia')}")
        if "best_cv_macro_f1" in experiment_info:
            st.write(f"**CV Macro F1:** {experiment_info['best_cv_macro_f1']:.4f}")
    except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
        st.warning("Konfigurasi eksperimen tidak dapat dibaca dari metrik_model.json.")

    st.divider()
    st.subheader("🎨 Kategori Stres")
    st.success("🟢 **Rendah** — PSS-10 0–13")
    st.warning("🟡 **Sedang** — PSS-10 14–26")
    st.error("🔴 **Tinggi** — PSS-10 27–40")

    st.divider()
    st.caption("Skor yang Anda masukkan tidak disimpan oleh aplikasi. Data yang dipublikasikan tidak memuat nama, NIM, usia, angkatan, jenis kelamin, ataupun ID responden.")
    st.caption("PSS-10 digunakan untuk membentuk target. PASS dan PSQI digunakan sebagai fitur model. PSS-10 tidak digunakan sebagai fitur untuk mencegah target leakage. SHAP menjelaskan keputusan model dan bukan hubungan sebab-akibat.")

# -----------------------------
# Header — presentation only
# -----------------------------
st.markdown(
    """
    <section class="hero-panel">
      <div class="hero-eyebrow">Dashboard penelitian · Universitas Sam Ratulangi</div>
      <div class="hero-title">Prediksi Tingkat Stres Mahasiswa</div>
      <p class="hero-subtitle">Mahasiswa semester akhir · Support Vector Machine (SVM) dengan pendekatan Explainable AI (SHAP).</p>
      <div class="hero-tags">
        <span class="hero-tag">SVM · Kernel RBF</span>
        <span class="hero-tag">Fitur: PASS + PSQI</span>
        <span class="hero-tag">Interpretabilitas: SHAP</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

# Compact overview cards using native metrics
counts = df["Tingkat_Stres"].value_counts()
total = len(df)
rendah = int(counts.get("Rendah", 0))
sedang = int(counts.get("Sedang", 0))
tinggi = int(counts.get("Tinggi", 0))

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("👥 Responden", total)
with m2:
    st.metric("🟢 Rendah", rendah, f"{rendah / total * 100:.2f}%" if total else "0.00%")
with m3:
    st.metric("🟡 Sedang", sedang, f"{sedang / total * 100:.2f}%" if total else "0.00%")
with m4:
    st.metric("🔴 Tinggi", tinggi, f"{tinggi / total * 100:.2f}%" if total else "0.00%")

st.divider()

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔎 Prediksi Individu",
    "📊 Distribusi 222 Responden",
    "🏫 Analisis Fakultas",
    "💡 Explainable AI (SHAP)",
    "📈 Performa Model",
])

# -----------------------------
# Tab 1
# -----------------------------
with tab1:
    st.header("Prediksi Tingkat Stres Individu")
    st.write("Masukkan skor **PASS** dan **PSQI** untuk melihat kategori yang diprediksi oleh model SVM terbaru.")

    with st.expander("ℹ️ Cara kerja sistem", expanded=False):
        st.markdown(
            """
1. **Input:** skor total **PASS** (rentang 18–90) dan skor global **PSQI** (rentang 0–21) yang sudah dihitung dari kuesioner.
2. **Validasi:** skor harus bilangan bulat dalam rentang teoretis instrumen. Skor valid di luar rentang data penelitian tetap diproses dengan peringatan.
3. **Model:** *StandardScaler* menstandardisasi kedua skor, lalu *Support Vector Machine* (kernel RBF) menentukan kategori **Rendah**, **Sedang**, atau **Tinggi**.
4. **Probabilitas:** persentase tiap kategori berasal dari model pendamping hasil kalibrasi sigmoid (bukan dari SHAP).
5. **Penjelasan SHAP:** menunjukkan seberapa besar PASS dan PSQI mendorong skor keputusan kategori yang diprediksi.
6. **Batasan:** ini prototipe penelitian dan bukan alat diagnosis klinis. Skor PSS-10 hanya dipakai untuk membentuk label saat pelatihan dan tidak diminta di sini.
            """
        )

    with st.expander("📋 Metode PASS dan PSQI (apa yang dimasukkan pada kolom skor)", expanded=False):
        st.markdown(
            """
**PASS — The Perceptions of Academic Stress Scale** (Bedewy & Gabriel, 2015)
- Kuesioner laporan diri **18 butir** dengan skala Likert 1–5 tentang tekanan untuk berprestasi, beban akademik, persepsi diri akademik, dan keterbatasan waktu.
- Arah skor diseragamkan sehingga **skor lebih tinggi = persepsi stres akademik lebih tinggi**.
- **Skor total PASS = jumlah 18 butir** (rentang teoretis 18–90).

**PSQI — Pittsburgh Sleep Quality Index** (Buysse et al., 1989)
- Kuesioner laporan diri **19 pertanyaan** tentang tidur selama satu bulan terakhir, yang membentuk **7 komponen**: kualitas tidur subjektif, latensi tidur, durasi tidur, efisiensi tidur kebiasaan, gangguan tidur, penggunaan obat tidur, dan disfungsi pada siang hari.
- Setiap komponen bernilai 0–3; **skor global PSQI = jumlah 7 komponen** (rentang 0–21). **Skor lebih tinggi = kualitas tidur lebih buruk**.
- Skor global di atas 5 lazim dibaca sebagai kualitas tidur buruk. Pembacaan ini hanya deskriptif; model memakai angka skor apa adanya.

**PSS-10 — Perceived Stress Scale** (Cohen et al., 1983) sebagai label
- 10 butir, skor 0–4, total 0–40: **Rendah 0–13, Sedang 14–26, Tinggi 27–40**.
- PSS-10 tidak dimasukkan sebagai input model dan tidak diminta di halaman ini.

Ketiganya adalah **instrumen pengukuran** (kuesioner laporan diri), bukan alat diagnosis klinis.
            """
        )

    c1, c2 = st.columns(2)
    with c1:
        pass_text = st.text_input(
            "📘 Nilai PASS",
            value="",
            placeholder="Masukkan skor bulat 18–90",
            help="Skor total PASS = jumlah 18 butir berskala 1–5 (rentang 18–90); skor lebih tinggi = persepsi stres akademik lebih tinggi."
        )
    with c2:
        psqi_text = st.text_input(
            "🌙 Nilai PSQI",
            value="",
            placeholder="Masukkan skor bulat 0–21",
            help="Skor global PSQI = jumlah 7 komponen (rentang 0–21); skor lebih tinggi = kualitas tidur lebih buruk."
        )

    # Skor instrumen harus berupa angka bulat yang sah. Nilai di luar rentang
    # teoretis tidak diproses sebagai skor kuesioner yang valid.
    pass_value = None
    psqi_value = None
    pass_format_invalid = False
    psqi_format_invalid = False

    if pass_text.strip():
        try:
            pass_value = float(pass_text.strip().replace(",", "."))
            if not np.isfinite(pass_value):
                pass_format_invalid = True
                pass_value = None
        except ValueError:
            pass_format_invalid = True

    if psqi_text.strip():
        try:
            psqi_value = float(psqi_text.strip().replace(",", "."))
            if not np.isfinite(psqi_value):
                psqi_format_invalid = True
                psqi_value = None
        except ValueError:
            psqi_format_invalid = True

    pass_observed_min = float(df["PASS"].min())
    pass_observed_max = float(df["PASS"].max())
    psqi_observed_min = float(df["PSQI"].min())
    psqi_observed_max = float(df["PSQI"].max())

    pass_not_integer = (
        pass_value is not None and not float(pass_value).is_integer()
    )
    psqi_not_integer = (
        psqi_value is not None and not float(psqi_value).is_integer()
    )
    pass_outside_theoretical = (
        pass_value is not None and not (18 <= pass_value <= 90)
    )
    psqi_outside_theoretical = (
        psqi_value is not None and not (0 <= psqi_value <= 21)
    )
    pass_outside_observed = (
        pass_value is not None
        and not (pass_observed_min <= pass_value <= pass_observed_max)
    )
    psqi_outside_observed = (
        psqi_value is not None
        and not (psqi_observed_min <= psqi_value <= psqi_observed_max)
    )

    input_invalid = (
        pass_format_invalid or psqi_format_invalid
        or pass_not_integer or psqi_not_integer
        or pass_outside_theoretical or psqi_outside_theoretical
    )

    if pass_format_invalid or psqi_format_invalid:
        invalid_messages = []
        if pass_format_invalid:
            invalid_messages.append("PASS harus berupa angka yang valid dan terbatas (finite).")
        if psqi_format_invalid:
            invalid_messages.append("PSQI harus berupa angka yang valid dan terbatas (finite).")
        st.error("Input tidak dapat dibaca. " + " ".join(invalid_messages))

    if pass_not_integer:
        st.error("PASS harus berupa skor bulat karena merupakan total skor item kuesioner.")
    if psqi_not_integer:
        st.error("PSQI harus berupa skor bulat karena merupakan skor global tujuh komponen.")

    if pass_outside_theoretical:
        st.error(
            f"PASS {pass_value:g} berada di luar rentang teoretis 18–90. "
            "Periksa kembali skor total PASS."
        )
    if psqi_outside_theoretical:
        st.error(
            f"PSQI {psqi_value:g} berada di luar rentang teoretis 0–21. "
            "Periksa kembali skor global PSQI."
        )

    range_messages = []
    if pass_outside_observed and not pass_outside_theoretical:
        range_messages.append(
            f"PASS {pass_value:g} berada di luar rentang pengamatan data "
            f"({pass_observed_min:.0f}–{pass_observed_max:.0f})."
        )
    if psqi_outside_observed and not psqi_outside_theoretical:
        range_messages.append(
            f"PSQI {psqi_value:g} berada di luar rentang pengamatan data "
            f"({psqi_observed_min:.0f}–{psqi_observed_max:.0f})."
        )
    if range_messages:
        st.warning(
            "Skor masih berada dalam rentang teoretis instrumen, tetapi di luar "
            "rentang yang diamati pada dataset. Model tetap dapat menghitung "
            "prediksi dan SHAP, namun hasil perlu ditafsirkan dengan hati-hati. "
            + " ".join(range_messages)
        )

    st.caption(
        "Input harus berupa skor bulat yang sah menurut rentang teoretis instrumen. "
        "Skor valid yang berada di luar rentang pengamatan dataset tetap dapat "
        "diproses, dengan peringatan."
    )

    if st.button(
        "🔍 Prediksi Tingkat Stres",
        type="primary",
        width="stretch",
        disabled=(
            input_invalid or pass_value is None or psqi_value is None
        ),
    ):
        if pass_value is None or psqi_value is None:
            st.warning("Masukkan skor PASS dan PSQI terlebih dahulu.")
        else:
            input_data = pd.DataFrame(

                [[pass_value, psqi_value]],
                columns=EXPECTED_FEATURES,
            )
        
            prediction = model.predict(input_data)[0]
        
            st.divider()
            st.subheader("Hasil Prediksi")
        
            if prediction == "Rendah":
                st.success(f"🟢 **{prediction.upper()}**")
            elif prediction == "Sedang":
                st.warning(f"🟡 **{prediction.upper()}**")
            else:
                st.error(f"🔴 **{prediction.upper()}**")
        
            st.write(f"**PASS:** {pass_value:g}")
            st.write(f"**PSQI:** {psqi_value:g}")
            st.markdown(
                f"Berdasarkan skor PASS **{pass_value:g}** dan PSQI **{psqi_value:g}**, model memprediksi kategori "
                f"stres **{prediction}** (rentang skor PSS-10 {PSS_RANGES[prediction]})."
            )
        
            st.info(
                "Hasil ini merupakan prediksi model SVM, "
                "bukan hasil pengukuran PSS-10 secara langsung."
            )

            show_probability(input_data, prediction)

            st.subheader("Posisi pada Wilayah Keputusan SVM")
            show_decision_regions(pass_value, psqi_value, prediction)

            st.subheader("Penjelasan SHAP")
            st.caption(
                "Grafik ini menjelaskan kontribusi PASS dan PSQI terhadap "
                "output keputusan kelas yang diprediksi. Nilai SHAP bukan "
                "probabilitas dan bukan bukti sebab-akibat."
            )

            try:
                explainer = create_shap_explainer()

                with st.spinner("Menghitung SHAP untuk input ini..."):
                    raw_shap = explainer.shap_values(
                        input_data,
                        nsamples=100
                    )

                class_index = list(model.classes_).index(prediction)

                # SHAP versions may return a list of per-class arrays
                # or a NumPy array with different axis arrangements.
                if isinstance(raw_shap, list):
                    if len(raw_shap) == len(model.classes_):
                        contributions = np.asarray(raw_shap[class_index])[0].reshape(-1)
                    elif len(raw_shap) == 1:
                        contributions = np.asarray(raw_shap[0])[0].reshape(-1)
                    else:
                        raise ValueError(
                            f"Jumlah array SHAP ({len(raw_shap)}) tidak sesuai "
                            f"dengan jumlah kelas ({len(model.classes_)})."
                        )
                else:
                    values = np.asarray(raw_shap)

                    if values.ndim == 3:
                        if values.shape == (1, len(EXPECTED_FEATURES), len(model.classes_)):
                            contributions = values[0, :, class_index]
                        elif values.shape == (len(model.classes_), 1, len(EXPECTED_FEATURES)):
                            contributions = values[class_index, 0, :]
                        else:
                            raise ValueError(
                                f"Bentuk array SHAP 3D tidak dikenali: {values.shape}"
                            )
                    elif values.ndim == 2 and values.shape == (1, len(EXPECTED_FEATURES)):
                        contributions = values[0, :]
                    else:
                        raise ValueError(
                            f"Bentuk hasil SHAP tidak dikenali: {values.shape}"
                        )

                contributions = np.asarray(contributions, dtype=float).reshape(-1)
                if len(contributions) != len(EXPECTED_FEATURES):
                    raise ValueError(
                        "Jumlah nilai SHAP tidak sama dengan jumlah fitur."
                    )

                shap_df = pd.DataFrame({
                    "Fitur": EXPECTED_FEATURES,
                    "Nilai Input": [
                        float(input_data.iloc[0][feature])
                        for feature in EXPECTED_FEATURES
                    ],
                    "Nilai SHAP": contributions,
                }).sort_values("Nilai SHAP")

                fig, ax = plt.subplots(figsize=(7, 3.5))
                colors = [
                    "#EF4444" if value < 0 else "#22C55E"
                    for value in shap_df["Nilai SHAP"]
                ]
                bars = ax.barh(
                    shap_df["Fitur"],
                    shap_df["Nilai SHAP"],
                    color=colors
                )
                # Tampilkan nilai SHAP tepat pada setiap batang.
                value_span = float(shap_df["Nilai SHAP"].max() - shap_df["Nilai SHAP"].min())
                label_offset = max(value_span * 0.025, 0.0005)
                for bar, value in zip(bars, shap_df["Nilai SHAP"]):
                    ax.text(
                        value + (label_offset if value >= 0 else -label_offset),
                        bar.get_y() + bar.get_height() / 2,
                        f"{value:+.5f}",
                        va="center",
                        ha="left" if value >= 0 else "right",
                        fontsize=9,
                        fontweight="bold",
                    )
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Kontribusi SHAP terhadap output keputusan")
                ax.set_title(f"Penjelasan untuk kelas {prediction}")
                plt.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

                st.dataframe(
                    shap_df,
                    width="stretch",
                    hide_index=True
                )
                st.caption(
                    "Nilai SHAP positif mendorong output keputusan kelas yang "
                    "dijelaskan ke arah lebih tinggi; nilai negatif mendorongnya "
                    "ke arah lebih rendah. Ini menjelaskan perilaku model, bukan "
                    "penyebab stres atau probabilitas kelas."
                )

            except Exception as e:
                st.error("Penjelasan SHAP gagal dihitung.")
                st.exception(e)

# -----------------------------
# Tab 2
# -----------------------------
with tab2:
    st.header("Distribusi Tingkat Stres")
    st.caption("Prediksi dihitung pada seluruh 222 responden, termasuk data latih. Tampilan ini bukan hasil evaluasi; lihat tab Performa Model untuk evaluasi pada 45 data uji.")
    st.write("Kategori aktual dibentuk dari skor PSS-10 pada responden penelitian.")

    # Hitung langsung dari label aktual; tidak memakai hasil prediksi model.
    actual_counts = (
        df["Tingkat_Stres"].astype(str).str.strip()
        .value_counts()
        .reindex(STRESS_CLASSES, fill_value=0)
        .astype(int)
    )
    actual_total = int(actual_counts.sum())
    if actual_total != len(df):
        st.error("Terjadi ketidaksesuaian perhitungan jumlah responden.")
        st.stop()
    if actual_total == 0:
        st.warning("Dataset tidak berisi kategori stres yang dapat dianalisis.")
        st.stop()
    actual_pct = actual_counts / actual_total * 100

    # Validasi angka yang ditampilkan.
    if actual_total != len(df):
        st.error("Terjadi ketidaksesuaian perhitungan jumlah responden.")
        st.stop()

    if actual_total == 222:
        expected = {"Rendah": 58, "Sedang": 111, "Tinggi": 53}
        if actual_counts.to_dict() != expected:
            st.warning(
                "Distribusi pada CSV berbeda dari distribusi dataset final "
                "(58/111/53). Periksa kembali artefak dataset."
            )

    # Kartu ringkasan.
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("👥 Total responden", f"{actual_total}")
    with c2:
        st.metric("🟢 Rendah", f"{actual_counts['Rendah']}", f"{actual_pct['Rendah']:.2f}%")
    with c3:
        st.metric("🟡 Sedang", f"{actual_counts['Sedang']}", f"{actual_pct['Sedang']:.2f}%")
    with c4:
        st.metric("🔴 Tinggi", f"{actual_counts['Tinggi']}", f"{actual_pct['Tinggi']:.2f}%")

    st.markdown("### Grafik Distribusi Aktual")

    chart_df = pd.DataFrame({
        "Kategori": STRESS_CLASSES,
        "Jumlah": [int(actual_counts[x]) for x in STRESS_CLASSES],
        "Persentase": [float(actual_pct[x]) for x in STRESS_CLASSES],
    })

    fig = px.bar(
        chart_df,
        x="Kategori",
        y="Jumlah",
        color="Kategori",
        text="Jumlah",
        category_orders={"Kategori": STRESS_CLASSES},
        color_discrete_map=STRESS_COLORS,
        custom_data=["Persentase"],
    )
    fig.update_traces(
        texttemplate="%{y} responden<br>(%{customdata[0]:.2f}%)",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Jumlah: %{y} responden<br>"
            "Persentase: %{customdata[0]:.2f}%"
            "<extra></extra>"
        ),
    )
    fig.update_layout(
        showlegend=False,
        height=460,
        xaxis_title="Tingkat Stres",
        yaxis_title="Jumlah Responden",
        margin=dict(l=25, r=25, t=25, b=25),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Angka pada grafik dihitung langsung dari kolom Tingkat_Stres. "
        "Persentase = jumlah kategori / total responden × 100%."
    )

    actual_table = pd.DataFrame({
        "Kategori": [f"{STRESS_ICONS[x]} {x}" for x in STRESS_CLASSES],
        "Jumlah": [int(actual_counts[x]) for x in STRESS_CLASSES],
        "Persentase": [f"{actual_pct[x]:.2f}%" for x in STRESS_CLASSES],
    })
    st.subheader("Distribusi Aktual")
    st.dataframe(actual_table, width="stretch", hide_index=True)

    pred_counts = (
        df["Prediksi_Batch"].astype(str).str.strip()
        .value_counts()
        .reindex(STRESS_CLASSES, fill_value=0)
        .astype(int)
    )
    pred_pct = pred_counts / actual_total * 100
    pred_table = pd.DataFrame({
        "Kategori Prediksi": [f"{STRESS_ICONS[x]} {x}" for x in STRESS_CLASSES],
        "Jumlah": [int(pred_counts[x]) for x in STRESS_CLASSES],
        "Persentase": [f"{pred_pct[x]:.2f}%" for x in STRESS_CLASSES],
    })
    st.subheader("Distribusi Hasil Prediksi Model")
    st.write("Distribusi prediksi model dapat berbeda dari distribusi kategori aktual.")
    st.dataframe(pred_table, width="stretch", hide_index=True)

    st.subheader("Ringkasan Skor menurut Kategori")
    rows = []
    for cat in STRESS_CLASSES:
        sub = df[df["Tingkat_Stres"].astype(str).str.strip() == cat]
        rows.append({
            "Kategori": f"{STRESS_ICONS[cat]} {cat}",
            "n": len(sub),
            "PASS (rata-rata ± SD)": f"{sub['PASS'].mean():.2f} ± {sub['PASS'].std():.2f}",
            "PSQI (rata-rata ± SD)": f"{sub['PSQI'].mean():.2f} ± {sub['PSQI'].std():.2f}",
        })
    rows.append({
        "Kategori": "Seluruh data",
        "n": len(df),
        "PASS (rata-rata ± SD)": f"{df['PASS'].mean():.2f} ± {df['PASS'].std():.2f}",
        "PSQI (rata-rata ± SD)": f"{df['PSQI'].mean():.2f} ± {df['PSQI'].std():.2f}",
    })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "SD = simpangan baku sampel (pembagi n − 1). Data per responden tidak ditampilkan dan tidak dapat diunduh "
        "dari aplikasi untuk melindungi privasi responden."
    )

    if actual_total != 222:
        st.warning(
            f"File saat ini berisi {actual_total} responden, bukan 222. "
            "Pastikan skor_responden_app.csv berasal dari notebook final."
        )

# -----------------------------
# Tab 3
# -----------------------------
with tab3:
    st.header("Analisis Berdasarkan Fakultas")
    st.write("Tabel berikut menggambarkan distribusi kategori stres aktual di dalam masing-masing fakultas pada data penelitian.")

    if fakultas_df is None:
        st.warning("File agregat_fakultas.csv tidak tersedia atau kolomnya tidak lengkap.")
    else:
        faculty = fakultas_df.set_index("Fakultas")[STRESS_CLASSES].astype(int)
        if int(faculty.to_numpy().sum()) != len(df):
            st.warning("Jumlah pada agregat fakultas tidak sama dengan jumlah responden pada data skor.")
        st.caption(
            "Hanya jumlah per fakultas dan kategori yang disajikan. Beberapa fakultas memiliki responden sedikit "
            "(mis. 8 orang), sehingga persentase di dalam fakultas tidak stabil dan tidak mewakili fakultas tersebut."
        )

        # Native table first
        st.subheader("Jumlah Responden")
        st.dataframe(faculty, width="stretch")

        # Stacked colored chart dengan label jumlah dan persentase per fakultas.
        fig, ax = plt.subplots(figsize=(12, max(4.8, len(faculty) * 0.48)))
        bottom = np.zeros(len(faculty), dtype=float)
        faculty_totals = faculty.sum(axis=1).to_numpy(dtype=float)
        for cat in STRESS_CLASSES:
            vals = faculty[cat].to_numpy(dtype=float)
            bars = ax.barh(
                faculty.index.astype(str),
                vals,
                left=bottom,
                label=cat,
                color=STRESS_COLORS[cat],
            )
            for i, (bar, value) in enumerate(zip(bars, vals)):
                total_in_faculty = faculty_totals[i]
                pct_value = (value / total_in_faculty * 100) if total_in_faculty else 0.0
                # Label di dalam segmen; segmen sangat kecil tetap tercantum
                # secara lengkap pada tabel jumlah dan persentase di bawah.
                if value > 0 and pct_value >= 5:
                    ax.text(
                        bottom[i] + value / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{int(value)} ({pct_value:.1f}%)",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white",
                        fontweight="bold",
                    )
            bottom += vals
        ax.set_xlabel("Jumlah responden")
        ax.set_title("Komposisi Kategori Stres per Fakultas", fontweight="bold")
        ax.legend(title="Kategori", ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        pct = (faculty.div(faculty.sum(axis=1), axis=0) * 100).round(2)
        st.subheader("Persentase dalam Masing-masing Fakultas")
        pct_display = pct.copy()
        pct_display.columns = [f"{col} (%)" for col in pct_display.columns]
        st.dataframe(
            pct_display.style.format("{:.2f}%"),
            width="stretch",
        )
        st.caption(
            "Label pada batang menampilkan jumlah responden dan persentase. "
            "Persentase dihitung terhadap total responden di fakultas yang sama. "
            "Segmen di bawah 5% tidak diberi label di dalam batang agar tidak bertumpuk; "
            "nilai lengkapnya tetap tersedia pada tabel."
        )

# -----------------------------
# Tab 4
# -----------------------------
with tab4:
    st.header("Explainable AI dengan SHAP")
    st.write("SHAP digunakan untuk menjelaskan kontribusi fitur **PASS** dan **PSQI** terhadap output keputusan model SVM.")
    st.info("Model SVM final tidak mengaktifkan estimasi probabilitas (probability=False). Karena itu, SHAP menjelaskan output **decision_function**, bukan probabilitas. Persentase pada tab Prediksi Individu berasal dari model pendamping terkalibrasi dan merupakan keluaran yang berbeda dari SHAP.")

    # Ringkasan global dihitung langsung dari nilai SHAP pada data uji.
    shap_file = "shap_values_testing.csv"
    expected_shap_columns = {
        "SHAP_PASS_Rendah", "SHAP_PSQI_Rendah",
        "SHAP_PASS_Sedang", "SHAP_PSQI_Sedang",
        "SHAP_PASS_Tinggi", "SHAP_PSQI_Tinggi",
    }
    try:
        shap_test = pd.read_csv(shap_file)
        missing_shap_columns = sorted(expected_shap_columns - set(shap_test.columns))
        if missing_shap_columns:
            raise ValueError(
                "Kolom SHAP yang diperlukan tidak ditemukan: "
                + ", ".join(missing_shap_columns)
            )
        if shap_test.empty:
            raise ValueError("File SHAP tidak berisi baris data.")

        shap_rows = []
        for class_name in STRESS_CLASSES:
            for feature in EXPECTED_FEATURES:
                column = f"SHAP_{feature}_{class_name}"
                values = pd.to_numeric(shap_test[column], errors="coerce")
                if values.isna().any() or not np.isfinite(values.to_numpy()).all():
                    raise ValueError(f"Kolom {column} berisi nilai kosong atau nonnumerik.")
                shap_rows.append({
                    "Kelas": class_name,
                    "Fitur": feature,
                    "Mean |SHAP|": float(values.abs().mean()),
                    "Mean SHAP": float(values.mean()),
                    "SHAP Min": float(values.min()),
                    "SHAP Max": float(values.max()),
                })
        shap_global = pd.DataFrame(shap_rows)
        st.caption(f"Ringkasan dihitung dari {len(shap_test)} baris pada {shap_file}.")
    except FileNotFoundError:
        st.error(
            f"File {shap_file} tidak ditemukan. Tambahkan file tersebut ke root "
            "repository agar ringkasan SHAP global dapat ditampilkan."
        )
        shap_global = pd.DataFrame(columns=[
            "Kelas", "Fitur", "Mean |SHAP|", "Mean SHAP", "SHAP Min", "SHAP Max"
        ])
    except Exception as e:
        st.error("Ringkasan SHAP global tidak dapat dihitung dari file SHAP.")
        st.exception(e)
        shap_global = pd.DataFrame(columns=[
            "Kelas", "Fitur", "Mean |SHAP|", "Mean SHAP", "SHAP Min", "SHAP Max"
        ])

    st.subheader("Global Feature Importance")
    st.caption(
        f"Mean absolute SHAP dihitung dari {len(shap_test) if 'shap_test' in locals() else 0} "
        "baris data uji pada artefak SHAP final."
    )

    if not shap_global.empty:
        # Kartu ringkasan per kelas
        r1, r2, r3 = st.columns(3)
        for col, cat in zip([r1, r2, r3], STRESS_CLASSES):
            row = shap_global[shap_global["Kelas"] == cat].set_index("Fitur")["Mean |SHAP|"]
            with col:
                if cat == "Rendah":
                    st.success(f"{STRESS_ICONS[cat]} **{cat}**")
                elif cat == "Sedang":
                    st.warning(f"{STRESS_ICONS[cat]} **{cat}**")
                else:
                    st.error(f"{STRESS_ICONS[cat]} **{cat}**")
                st.metric("PASS", f"{row['PASS']:.6f}")
                st.metric("PSQI", f"{row['PSQI']:.6f}")

        st.subheader("Tabel Nilai SHAP")
        st.dataframe(
            shap_global.style.format({c: "{:.6f}" for c in ["Mean |SHAP|", "Mean SHAP", "SHAP Min", "SHAP Max"]}),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Perbandingan Mean Absolute SHAP")
        pivot = shap_global.pivot(index="Kelas", columns="Fitur", values="Mean |SHAP|").loc[STRESS_CLASSES]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = np.arange(len(STRESS_CLASSES))
        width = 0.34
        bars_pass = ax.bar(x - width / 2, pivot["PASS"], width, label="PASS", color="#4F46E5")
        bars_psqi = ax.bar(x + width / 2, pivot["PSQI"], width, label="PSQI", color="#06B6D4")
        # Nilai Mean |SHAP| ditampilkan di atas masing-masing batang.
        for bars in (bars_pass, bars_psqi):
            for bar in bars:
                value = bar.get_height()
                ax.annotate(
                    f"{value:.5f}",
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(STRESS_CLASSES)
        ax.set_ylabel("Mean |SHAP|")
        ax.set_title("Kontribusi Rata-rata Fitur berdasarkan Kelas", fontweight="bold")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.subheader("Interpretasi")
        for cat in STRESS_CLASSES:
            class_rows = shap_global[shap_global["Kelas"] == cat].set_index("Fitur")
            pass_mean = class_rows.loc["PASS", "Mean |SHAP|"]
            psqi_mean = class_rows.loc["PSQI", "Mean |SHAP|"]
            if pass_mean > psqi_mean:
                lead_feature, lead_value = "PASS", pass_mean
                other_feature, other_value = "PSQI", psqi_mean
            else:
                lead_feature, lead_value = "PSQI", psqi_mean
                other_feature, other_value = "PASS", pass_mean
            st.write(
                f"**Kelas {cat}:** {lead_feature} memiliki mean absolute SHAP "
                f"{lead_value:.6f}, sedangkan {other_feature} {other_value:.6f} "
                f"(selisih {lead_value - other_value:.6f})."
            )
        st.caption("Nilai tersebut menunjukkan besarnya kontribusi fitur terhadap output keputusan model pada data yang dianalisis. Nilai SHAP tidak membuktikan hubungan sebab-akibat.")

    if not shap_global.empty:
        st.subheader("Ringkasan Global (rata-rata ketiga kelas)")
        glob = shap_global.groupby("Fitur", as_index=False)["Mean |SHAP|"].mean().set_index("Fitur").loc[EXPECTED_FEATURES]
        glob["Proporsi relatif"] = glob["Mean |SHAP|"] / glob["Mean |SHAP|"].sum() * 100
        glob_view = glob.reset_index().rename(columns={"Mean |SHAP|": "Mean absolute SHAP"})
        st.dataframe(
            glob_view.style.format({"Mean absolute SHAP": "{:.6f}", "Proporsi relatif": "{:.2f}%"}),
            width="stretch", hide_index=True,
        )
        st.caption(
            f"Selisih PASS dan PSQI hanya {abs(glob.loc['PASS', 'Mean |SHAP|'] - glob.loc['PSQI', 'Mean |SHAP|']):.6f}. "
            "Proporsi ini bukan persentase penyebab stres dan bukan probabilitas kelas."
        )

        st.subheader("Uji Sensitivitas terhadap Data Latar Belakang")
        try:
            sens = pd.read_csv("shap_sensitivity.csv")
            st.dataframe(
                sens.style.format({"PASS": "{:.4f}", "PSQI": "{:.4f}", "Selisih (PASS - PSQI)": "{:+.4f}"}),
                width="stretch", hide_index=True,
            )
            st.caption(
                "Urutan kontribusi global PASS dan PSQI berubah menurut pilihan data latar belakang. Karena model hanya memiliki "
                "dua fitur, KernelExplainer menghitung nilai Shapley secara eksak sehingga jumlah sampel (nsamples) tidak "
                "memengaruhi hasil; yang memengaruhi adalah data latar belakang. Salah satu fitur tidak dapat dinyatakan "
                "selalu lebih penting."
            )
        except FileNotFoundError:
            st.info("File shap_sensitivity.csv tidak tersedia.")

    st.info(
        "Penjelasan SHAP untuk satu input tersedia pada tab Prediksi Individu. "
        "Contoh statis tidak ditampilkan agar tidak tertukar dengan hasil "
        "prediksi aktual yang dihitung dari model saat aplikasi dijalankan."
    )

st.divider()
st.markdown('<div class="app-footer">Prediksi Tingkat Stres Mahasiswa Semester Akhir UNSRAT · Support Vector Machine (SVM) + Explainable AI (SHAP)</div>', unsafe_allow_html=True)


# -----------------------------
# Tab 5 — Evaluasi model dari artefak Google Colab
# -----------------------------
with tab5:
    st.header("Performa Model SVM")
    st.write(
        "Metrik dihitung dari `hasil_prediksi_testing.csv` yang diekspor oleh notebook Google Colab. "
        "Dengan demikian, tabel evaluasi tidak bergantung pada angka yang diketik manual di aplikasi."
    )

    test_path = "hasil_prediksi_testing.csv"
    metrics_path = "metrik_model.json"

    try:
        test_df = pd.read_csv(test_path)
        required_test_columns = ["Tingkat_Stres_Aktual", "Tingkat_Stres_Prediksi"]
        missing_test_columns = [c for c in required_test_columns if c not in test_df.columns]
        if missing_test_columns:
            raise ValueError(
                "Kolom wajib tidak ditemukan pada hasil pengujian: "
                + ", ".join(missing_test_columns)
            )
        if test_df.empty:
            raise ValueError("File hasil pengujian tidak berisi data.")

        y_true = test_df["Tingkat_Stres_Aktual"].astype(str)
        y_pred_test = test_df["Tingkat_Stres_Prediksi"].astype(str)
        invalid_labels = (set(y_true) | set(y_pred_test)) - set(STRESS_CLASSES)
        if invalid_labels:
            raise ValueError(f"Label kelas tidak dikenali: {sorted(invalid_labels)}")

        cm = confusion_matrix(y_true, y_pred_test, labels=STRESS_CLASSES)
        calculated_metrics = {
            "Accuracy": accuracy_score(y_true, y_pred_test),
            "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred_test),
            "Macro Precision": precision_score(
                y_true, y_pred_test, labels=STRESS_CLASSES, average="macro", zero_division=0
            ),
            "Macro Recall": recall_score(
                y_true, y_pred_test, labels=STRESS_CLASSES, average="macro", zero_division=0
            ),
            "Macro F1": f1_score(
                y_true, y_pred_test, labels=STRESS_CLASSES, average="macro", zero_division=0
            ),
            "Weighted F1": f1_score(
                y_true, y_pred_test, labels=STRESS_CLASSES, average="weighted", zero_division=0
            ),
        }

        st.caption(
            f"Sumber: `{test_path}` · jumlah data uji: {len(test_df)} "
            "(diharapkan 45 pada pembagian 80:20 dari 222 responden)."
        )
        st.subheader("Metrik Evaluasi")
        metric_order = [
            "Accuracy", "Balanced Accuracy", "Macro Precision",
            "Macro Recall", "Macro F1", "Weighted F1"
        ]
        metric_cols = st.columns(3)
        for i, metric_name in enumerate(metric_order):
            with metric_cols[i % 3]:
                st.metric(metric_name, f"{calculated_metrics[metric_name] * 100:.2f}%")

        st.subheader("Confusion Matrix")
        cm_df = pd.DataFrame(
            cm,
            index=[f"Aktual {name}" for name in STRESS_CLASSES],
            columns=[f"Prediksi {name}" for name in STRESS_CLASSES],
        )
        st.dataframe(cm_df, width="stretch")

        # Heatmap menampilkan jumlah kasus dan persentase per baris
        # (persentase terhadap seluruh data aktual pada kelas tersebut).
        row_totals = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(
            cm,
            row_totals,
            out=np.zeros_like(cm, dtype=float),
            where=row_totals != 0,
        ) * 100
        fig, ax = plt.subplots(figsize=(8, 5.5))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(np.arange(len(STRESS_CLASSES)))
        ax.set_yticks(np.arange(len(STRESS_CLASSES)))
        ax.set_xticklabels(STRESS_CLASSES)
        ax.set_yticklabels(STRESS_CLASSES)
        ax.set_xlabel("Kelas Prediksi")
        ax.set_ylabel("Kelas Aktual")
        ax.set_title("Confusion Matrix: Jumlah dan Persentase per Kelas Aktual")
        threshold = (cm.max() / 2) if cm.size and cm.max() > 0 else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                text_color = "white" if cm[i, j] > threshold else "#172554"
                ax.text(
                    j, i,
                    f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontweight="bold",
                )
        fig.colorbar(image, ax=ax, label="Jumlah data")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(
            "Setiap sel menampilkan jumlah data dan persentase dari baris kelas aktual "
            "yang sama. Contoh: persentase pada baris Rendah dihitung dari seluruh "
            "responden yang kelas aktualnya Rendah. Diagonal menunjukkan prediksi benar."
        )

        st.subheader("Laporan Klasifikasi per Kelas")
        report = classification_report(
            y_true,
            y_pred_test,
            labels=STRESS_CLASSES,
            output_dict=True,
            zero_division=0,
        )
        report_rows = []
        for label in STRESS_CLASSES:
            item = report[label]
            report_rows.append({
                "Kelas": label,
                "Precision": item["precision"],
                "Recall": item["recall"],
                "F1-score": item["f1-score"],
                "Support": int(item["support"]),
            })
        report_df = pd.DataFrame(report_rows)
        st.dataframe(
            report_df.style.format({
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-score": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )

        # Cocokkan metrik yang dihitung dari CSV dengan metrik yang diekspor notebook.
        try:
            with open(metrics_path, "r", encoding="utf-8") as metrics_file:
                experiment = json.load(metrics_file)
            saved_metrics = experiment.get("metrics", {})
            comparison_keys = [
                "Accuracy", "Balanced Accuracy", "Macro Precision", "Macro Recall", "Macro F1"
            ]
            discrepancies = []
            for key in comparison_keys:
                if key not in saved_metrics:
                    discrepancies.append(f"{key}: tidak tersedia di {metrics_path}")
                elif abs(float(saved_metrics[key]) - calculated_metrics[key]) > 1e-6:
                    discrepancies.append(
                        f"{key}: JSON={float(saved_metrics[key]):.6f}, "
                        f"CSV={calculated_metrics[key]:.6f}"
                    )
            if discrepancies:
                st.warning("Metrik JSON dan CSV berbeda:\n- " + "\n- ".join(discrepancies))
            else:
                st.success(
                    "Audit berhasil: metrik dari hasil_prediksi_testing.csv sesuai dengan "
                    "metrik yang tersimpan di metrik_model.json."
                )
        except FileNotFoundError:
            st.warning(f"`{metrics_path}` tidak ditemukan; metrik tetap dihitung dari CSV pengujian.")
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            st.warning(f"File `{metrics_path}` tidak dapat dibaca untuk audit: {e}")

        st.subheader("Konfigurasi Model dari Notebook")
        config_items = [
            ("Algoritma", "Support Vector Machine"),
            ("Kernel", "RBF"),
            ("Standardisasi", "StandardScaler"),
            ("Fitur", " + ".join(feature_names)),
            ("Jumlah data uji", str(len(test_df))),
        ]
        try:
            with open(metrics_path, "r", encoding="utf-8") as metrics_file:
                experiment = json.load(metrics_file)
            best_params = experiment.get("best_params", {})
            param_labels = {
                "svc__C": "C",
                "svc__gamma": "Gamma",
                "svc__class_weight": "Class weight",
            }
            for key, label in param_labels.items():
                if key in best_params:
                    config_items.append((label, str(best_params[key])))
            if "best_cv_macro_f1" in experiment:
                config_items.append((
                    "CV Macro F1 (GridSearchCV)",
                    f"{float(experiment['best_cv_macro_f1']):.6f}",
                ))
            if "random_state" in experiment:
                config_items.append(("Random state", str(experiment["random_state"])))
        except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
            config_items.extend([
                ("C", "10"),
                ("Gamma", "scale"),
                ("Class weight", "balanced"),
            ])
        config_df = pd.DataFrame(config_items, columns=["Komponen", "Nilai"])
        st.dataframe(config_df, width="stretch", hide_index=True)

        try:
            with open(metrics_path, "r", encoding="utf-8") as metrics_file:
                base_metrics = json.load(metrics_file).get("baseline_metrics")
        except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
            base_metrics = None
        if base_metrics:
            st.subheader("Perbandingan Baseline dan Model Final (data uji)")
            cmp_rows = [
                {"Metrik": k, "Baseline": f"{base_metrics[k] * 100:.2f}%", "Model final": f"{calculated_metrics[k] * 100:.2f}%"}
                for k in ["Accuracy", "Balanced Accuracy", "Macro F1"] if k in base_metrics
            ]
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)
            st.caption("Baseline: SVM kernel RBF dengan parameter bawaan tanpa class_weight, pada pembagian data yang sama.")

        for ablation_file, ablation_title, ablation_note in [
            ("ablasi_komponen.csv", "Studi Ablasi Komponen Model",
             "Setiap baris menambah satu komponen pada baseline. Data uji hanya 45 responden (satu responden ≈ 2,2 poin persentase accuracy)."),
            ("ablasi_fitur.csv", "Studi Ablasi Fitur",
             "Setiap himpunan fitur dituning ulang dengan grid dan validasi silang yang sama. Baca skor uji bersama CV macro F1 pada data latih."),
        ]:
            try:
                ablation_df = pd.read_csv(ablation_file)
                numeric_cols = ablation_df.select_dtypes("number").columns
                shown = ablation_df.drop(columns=[c for c in ["Parameter terbaik"] if c in ablation_df.columns])
                st.subheader(ablation_title)
                st.dataframe(
                    shown.style.format({c: "{:.4f}" for c in numeric_cols if c in shown.columns}),
                    width="stretch", hide_index=True,
                )
                st.caption(ablation_note)
            except FileNotFoundError:
                pass

        st.info(
            "Balanced accuracy merata-ratakan recall antarkelas, sedangkan accuracy "
            "mengukur proporsi seluruh prediksi yang benar. Keduanya dapat berbeda "
            "ketika distribusi kelas tidak seimbang."
        )
        st.warning(
            "Data uji pada eksperimen final berisi 45 responden. Jumlah sampel per kelas tetap perlu diperhatikan "
            "karena sangat kecil (12, 22, dan 11). Karena itu, interpretasikan metrik per kelas secara hati-hati; "
            "hasil ini belum menjamin performa yang sama pada populasi mahasiswa secara umum."
        )

    except FileNotFoundError:
        st.error(
            f"File `{test_path}` tidak ditemukan. Tambahkan artefak hasil ekspor notebook "
            "Google Colab ke direktori yang sama dengan app.py."
        )
    except Exception as e:
        st.error("Evaluasi model tidak dapat dihitung dari artefak notebook.")
        st.exception(e)
