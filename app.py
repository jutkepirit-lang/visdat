import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.charts import (
    plot_priority_distribution,
    plot_top_risk,
    plot_elbow_silhouette,
    plot_cluster_profiles,
    plot_regression_scatter,
    plot_coefficients,
    plot_confusion_matrix,
    plot_svm_metrics,
)
from src.data_loader import (
    load_disaster_dataset,
    load_real_geojson_or_generate,
    merge_geojson_data,
)
from src.map_builder import build_folium_map
from src.ml_pipeline import train_ml_models, simulate_green_infrastructure
from src.recommendations import get_cluster_recommendation, get_priority_recommendation


def format_priority_regions(data):
    high_priority = data[data["prioritas_svm"] == "Prioritas Tinggi"].sort_values(
        "skor_kerawanan",
        ascending=False,
    ).head(10)
    if high_priority.empty:
        return "Tidak ada wilayah Prioritas Tinggi pada filter saat ini."
    return "\n".join(
        f"- {row['nama_wilayah']} ({row['provinsi']}), skor {row['skor_kerawanan']:.1f}"
        for _, row in high_priority.iterrows()
    )


def build_assistant_context(data, trained_model, province, disaster):
    high_count = int((data["prioritas_svm"] == "Prioritas Tinggi").sum())
    cluster_profiles = trained_model["cluster_profiles"].to_string()
    return (
        "Anda adalah Green Risk Assistant, asisten analisis dashboard kerawanan bencana "
        "Indonesia. Jawab dalam Bahasa Indonesia. Gunakan hanya fakta pada konteks berikut "
        "dan jangan mengarang nilai atau nama wilayah. Jika data tidak cukup, nyatakan "
        "keterbatasannya. Berikan rekomendasi sebagai saran, bukan kepastian prediksi.\n\n"
        f"Filter aktif: Provinsi={province}; Jenis bencana={disaster}.\n"
        f"Jumlah wilayah pada hasil filter: {len(data)}.\n"
        f"Jumlah Prioritas Tinggi (prediksi SVM): {high_count}.\n"
        f"Rata-rata RTH: {data['rth_persen'].mean():.2f}%.\n"
        f"Rata-rata skor kerawanan: {data['skor_kerawanan'].mean():.2f}.\n"
        f"Metrik R² Linear Regression: {trained_model['regression_metrics']['R2']:.3f} "
        "(model dilatih pada dataset sebelum filter dashboard).\n"
        "Daftar 10 wilayah Prioritas Tinggi teratas menurut skor kerawanan:\n"
        f"{format_priority_regions(data)}\n\n"
        "Profil rata-rata klaster K-Means (hasil model pada dataset sebelum filter):\n"
        f"{cluster_profiles}"
    )


def answer_assistant_offline(question, data, trained_model):
    query = question.casefold()
    high_priority = data[data["prioritas_svm"] == "Prioritas Tinggi"].sort_values(
        "skor_kerawanan",
        ascending=False,
    )

    if "rth" in query and any(word in query for word in ("pengaruh", "hubungan", "dampak", "korelasi")):
        correlation = data["rth_persen"].corr(data["skor_kerawanan"])
        rth_index = trained_model["regression_features"].index("rth_persen")
        coefficient = float(trained_model["regression"].coef_[rth_index])
        if pd.isna(correlation):
            relation = "Korelasi tidak dapat dihitung karena variasi data tidak mencukupi."
        else:
            direction = "negatif" if correlation < 0 else "positif" if correlation > 0 else "mendekati nol"
            relation = f"Korelasi pada data filter saat ini {direction} (r={correlation:.2f})."
        return (
            f"{relation} Pada model Linear Regression yang dilatih dengan seluruh data, "
            f"koefisien RTH adalah {coefficient:.3f} dan R²={trained_model['regression_metrics']['R2']:.3f}. "
            "Korelasi maupun koefisien model tidak membuktikan hubungan sebab-akibat."
        )

    if any(word in query for word in ("rekomendasi", "green infrastructure", "banjir", "longsor", "abrasi")):
        if "banjir" in query:
            disaster_type = "banjir"
        elif "longsor" in query:
            disaster_type = "longsor"
        elif "abrasi" in query:
            disaster_type = "abrasi"
        else:
            disaster_modes = data["jenis_bencana_dominan"].mode()
            disaster_type = str(disaster_modes.iloc[0]) if not disaster_modes.empty else "umum"
        recommendation = get_priority_recommendation("Prioritas Tinggi", disaster_type)
        return f"Rekomendasi untuk {disaster_type}: {recommendation}"

    if "prioritas tinggi" in query:
        return (
            f"Ada {len(high_priority)} wilayah Prioritas Tinggi pada hasil filter. "
            f"Daftar teratas berdasarkan skor kerawanan:\n{format_priority_regions(data)}"
        )

    if any(word in query for word in ("daerah mana", "wilayah mana", "paling rawan", "tertinggi")):
        top_regions = data.sort_values("skor_kerawanan", ascending=False).head(10)
        lines = "\n".join(
            f"- {row['nama_wilayah']} ({row['provinsi']}), skor {row['skor_kerawanan']:.1f}"
            for _, row in top_regions.iterrows()
        )
        return f"Wilayah dengan skor kerawanan tertinggi pada hasil filter:\n{lines}"

    if "rth" in query or "ruang terbuka hijau" in query:
        return f"Rata-rata RTH pada {len(data)} wilayah yang sedang difilter adalah {data['rth_persen'].mean():.2f}%."

    if "jumlah" in query or "berapa" in query or "prioritas" in query:
        return f"Terdapat {len(high_priority)} wilayah Prioritas Tinggi dari {len(data)} wilayah pada hasil filter."

    return (
        f"Ringkasan filter saat ini: {len(data)} wilayah, {len(high_priority)} Prioritas Tinggi, "
        f"rata-rata RTH {data['rth_persen'].mean():.2f}%, dan rata-rata skor kerawanan "
        f"{data['skor_kerawanan'].mean():.2f}. Tanyakan tentang wilayah berisiko, RTH, "
        "prioritas, atau rekomendasi Green Infrastructure untuk detail."
    )


def ask_gemini(api_key, conversation, context):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=conversation,
        config=types.GenerateContentConfig(
            system_instruction=context,
            temperature=0.25,
        ),
    )
    if not response.text or not response.text.strip():
        raise ValueError("Gemini mengembalikan jawaban kosong.")
    return response.text.strip()


st.set_page_config(
    page_title="Dashboard Kerawanan Bencana & Green Infrastructure",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --emerald-900: #064E3B;
        --emerald-700: #047857;
        --green-600: #059669;
        --emerald-500: #10B981;
        --sky-700: #0369A1;
        --sky-500: #0EA5E9;
        --amber-600: #D97706;
        --amber-500: #F59E0B;
        --coral-600: #E11D48;
        --coral-500: #F43F5E;
        --slate-950: #0F172A;
        --slate-600: #475569;
        --slate-200: #E2E8F0;
        --surface: #FFFFFF;
    }

    html, body, [class*="css"] {
        font-family: "Plus Jakarta Sans", "Inter", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 92% 4%, rgba(56, 189, 248, .12), transparent 22rem),
            radial-gradient(circle at 8% 18%, rgba(16, 185, 129, .10), transparent 20rem),
            #F1F5F9;
        color: var(--slate-950);
    }
    [data-testid="stHeader"] {
        background: rgba(241, 245, 249, .82);
        backdrop-filter: blur(10px);
    }
    [data-testid="stMain"] .block-container {
        max-width: 1500px;
        padding-top: 3.75rem !important;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ECFDF5 0%, #F0F9FF 60%, #F8FAFC 100%);
        border-right: 1px solid #CBD5E1;
        box-shadow: 8px 0 24px rgba(15, 23, 42, .025);
    }
    [data-testid="stSidebar"] * { color: #334155; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="radio"] label {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * { color: #0F172A !important; }
    [data-testid="stSidebar"] input[role="combobox"] {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
    }
    [data-testid="stSidebar"] hr { border-color: #E2E8F0; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #64748B;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--slate-200);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 4px 20px rgba(15, 23, 42, .05);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(15, 23, 42, .09);
    }
    [data-testid="stMetricLabel"] { color: var(--slate-600); }
    [data-testid="stMetricLabel"] p {
        white-space: normal;
        overflow-wrap: anywhere;
        line-height: 1.25;
    }
    [data-testid="stMetricValue"] {
        color: var(--slate-950);
        font-size: clamp(1.25rem, 2vw, 2rem);
        font-weight: 800;
        white-space: nowrap;
    }

    [data-testid="stTabs"] [role="tablist"] {
        gap: 8px;
        padding: 6px;
        margin-bottom: 18px;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        background: #FFFFFF;
        box-shadow: 0 4px 16px rgba(15, 23, 42, .035);
        width: fit-content;
        max-width: 100%;
        overflow-x: auto;
    }
    [data-testid="stTabs"] button[role="tab"] {
        border: 0;
        border-radius: 11px;
        padding: 10px 15px;
        color: var(--slate-600);
        background: transparent;
        transition: all .18s ease;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #FFFFFF !important;
        background: #10B981 !important;
        box-shadow: 0 5px 14px rgba(16, 185, 129, .22);
        font-weight: 800;
    }
    [data-testid="stTabs"] [role="tab"]:hover { background: #ECFDF5; color: #047857; }
    [data-testid="stTabs"] [aria-selected="true"]:hover { background: #10B981; color: #FFFFFF; }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--slate-200);
        border-radius: 14px;
        overflow: hidden;
        background: #FFFFFF;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        background: #FFFFFF !important;
        box-shadow: 0 4px 20px rgba(15, 23, 42, .05) !important;
        padding: 18px;
    }
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
        border-radius: 10px;
        font-weight: 650;
        transition: all .18s ease;
    }
    [data-testid="stDownloadButton"] button {
        background: var(--emerald-700);
        border-color: var(--emerald-700);
        color: white;
    }
    [data-testid="stDownloadButton"] button:hover {
        background: var(--emerald-900);
        border-color: var(--emerald-900);
        color: white;
    }
    h1, h2, h3 { color: var(--slate-950); letter-spacing: -.025em; }
    p, label, [data-testid="stMarkdownContainer"] { color: #475569; }

    .dashboard-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        padding: 30px 34px;
        margin: 0 0 24px;
        border: 1px solid #A7F3D0;
        border-radius: 22px;
        background: linear-gradient(115deg, #ECFDF5 0%, #F0F9FF 58%, #E0F2FE 100%);
        box-shadow: 0 10px 30px rgba(14, 165, 233, .08);
    }
    .hero-eyebrow {
        color: #047857;
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .hero-title {
        margin: 8px 0 6px;
        color: #0F172A;
        font-size: clamp(1.7rem, 3vw, 2.45rem);
        font-weight: 800;
        line-height: 1.15;
    }
    .hero-copy { margin: 0; color: #475569; font-size: 1rem; }
    .hero-badge {
        flex: 0 0 auto;
        padding: 12px 16px;
        border: 1px solid #6EE7B7;
        border-radius: 999px;
        background: linear-gradient(135deg, #10B981, #059669);
        color: #FFFFFF;
        font-size: .85rem;
        font-weight: 800;
        box-shadow: 0 8px 18px rgba(5, 150, 105, .16);
    }
    .section-heading {
        margin: 24px 0 12px;
        color: #0F172A;
        font-size: 1.15rem;
        font-weight: 800;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 18px;
    }
    .kpi-card {
        position: relative;
        min-height: 118px;
        padding: 18px 20px;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        background: #FFFFFF;
        box-shadow: 0 4px 20px rgba(15, 23, 42, .05);
        transition: transform .18s ease, box-shadow .18s ease;
        overflow: hidden;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(15, 23, 42, .09);
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        left: 0;
        top: 0;
        bottom: 0;
        width: 5px;
        background: var(--kpi-accent);
    }
    .kpi-card.blue { --kpi-accent: #0EA5E9; --kpi-icon-bg: #E0F2FE; --kpi-icon: #0284C7; }
    .kpi-card.coral { --kpi-accent: #F43F5E; --kpi-icon-bg: #FFE4E6; --kpi-icon: #E11D48; }
    .kpi-card.emerald { --kpi-accent: #10B981; --kpi-icon-bg: #D1FAE5; --kpi-icon: #059669; }
    .kpi-card.amber { --kpi-accent: #F59E0B; --kpi-icon-bg: #FEF3C7; --kpi-icon: #D97706; }
    .kpi-label {
        min-height: 40px;
        padding-right: 46px;
        color: #64748B;
        font-size: .78rem;
        font-weight: 700;
        line-height: 1.35;
    }
    .kpi-value {
        color: #0F172A;
        font-size: clamp(1.5rem, 2.4vw, 2.15rem);
        font-weight: 800;
        line-height: 1;
        letter-spacing: -.04em;
    }
    .kpi-icon {
        position: absolute;
        right: 14px;
        top: 14px;
        display: grid;
        place-items: center;
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: var(--kpi-icon-bg);
        color: var(--kpi-icon);
        font-size: 1rem;
    }
    @media (max-width: 700px) {
        [data-testid="stMain"] .block-container { padding: 1.25rem 1rem 2rem; }
        .dashboard-hero { align-items: flex-start; flex-direction: column; padding: 23px; }
        [data-testid="stTabs"] [role="tablist"] { overflow-x: auto; }
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 450px) {
        .kpi-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CSV_PATH = ROOT / "data" / "Jumlah-Kejadian-Bencana (1).csv"
DATA_DIR = ROOT / "data"

with st.sidebar:
    st.title("🌿 Green Risk")
    st.caption("Dashboard Kerawanan Bencana Indonesia")
    st.divider()

    basemap = st.radio(
        "Basemap",
        ["Esri World Street Map", "Esri World Topographic Map"],
        horizontal=False,
    )
    st.divider()

    df_raw = load_disaster_dataset(str(CSV_PATH))
    province_options = ["Semua Provinsi"] + sorted(df_raw["provinsi"].unique())
    selected_province = st.selectbox("Provinsi", province_options)
    disaster_options = ["Semua Jenis Bencana"] + sorted(df_raw["jenis_bencana_dominan"].unique())
    selected_disaster = st.selectbox("Jenis bencana dominan", disaster_options)

    st.divider()
    st.caption("Lapisan peta")
    active_layer = st.radio(
        "Pilih lapisan aktif",
        [
            "Tingkat Kerawanan Bencana",
            "Klaster K-Means",
            "Prediksi Dampak Linear Regression",
            "Kelas Prioritas SVM",
        ],
    )
    with st.expander("Pengaturan Green Risk Assistant"):
        try:
            configured_gemini_key = st.secrets.get("GEMINI_API_KEY", "")
        except st.errors.StreamlitSecretNotFoundError:
            configured_gemini_key = ""
        entered_gemini_key = st.text_input(
            "Gemini API key (opsional)",
            type="password",
            key="green_risk_gemini_api_key",
            help="Key dari Streamlit secrets lebih diutamakan. Tanpa key, asisten memakai mode offline.",
        )
        st.caption(
            "API key dipakai hanya untuk permintaan Gemini dan tidak disimpan dalam riwayat chat."
        )

model = train_ml_models(df_raw)
df = model["df"].copy()

if selected_province != "Semua Provinsi":
    df = df[df["provinsi"] == selected_province]
if selected_disaster != "Semua Jenis Bencana":
    df = df[df["jenis_bencana_dominan"] == selected_disaster]

if df.empty:
    st.warning("Tidak ada data untuk kombinasi filter yang dipilih. Silakan ubah filter Provinsi atau Jenis Bencana.")
    st.stop()

geojson = load_real_geojson_or_generate(
    str(DATA_DIR),
)
geojson, _ = merge_geojson_data(geojson, model["df"])

st.markdown(
    """
    <header class="dashboard-hero flex items-center justify-between">
        <div>
            <div class="hero-eyebrow">Dashboard analitik • Indonesia</div>
            <h1 class="hero-title">Pemetaan Kerawanan Bencana</h1>
            <p class="hero-copy">Analisis wilayah dan strategi Green Infrastructure berbasis data.</p>
        </div>
        <div class="hero-badge">🌿 Green Infrastructure</div>
    </header>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-heading">Ringkasan Nasional</div>', unsafe_allow_html=True)

kpi_values = [
    ("blue", "▦", "Kab/Kota Dianalisis", f"{len(df):,}".replace(",", ".")),
    ("coral", "!", "Prioritas Tinggi", str(int((df["prioritas_svm"] == "Prioritas Tinggi").sum()))),
    ("emerald", "♣", "Rata-rata RTH", f"{df['rth_persen'].mean():.1f}%"),
    ("amber", "◆", "Rata-rata Skor Kerawanan", f"{df['skor_kerawanan'].mean():.1f}"),
]
kpi_html = '<div class="kpi-grid">' + "".join(
    f'<div class="kpi-card {color}">'
    f'<span class="kpi-icon">{icon}</span>'
    f'<div class="kpi-label">{label}</div>'
    f'<div class="kpi-value">{value}</div>'
    f'</div>'
    for color, icon, label, value in kpi_values
) + '</div>'
st.markdown(kpi_html, unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Peta & Ringkasan",
    "◉ Analisis Klaster",
    "📈 Hubungan & Prediksi",
    "✅ Prioritas & Tata Ruang Hijau",
    "💬 Tanya Asisten AI",
])

with tab1:
    left, right = st.columns([2.2, 1])
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-heading">Peta Interaktif</div>', unsafe_allow_html=True)
            selected_code = st.session_state.get("selected_region_code", "")
            fmap = build_folium_map(
                geojson,
                df,
                active_layer,
                basemap,
                selected_code=selected_code,
            )
            map_response = st_folium(fmap, width=None, height=520, returned_objects=["last_object_clicked"])

    with right:
        with st.container(border=True):
            st.markdown('<div class="section-heading">Detail Wilayah</div>', unsafe_allow_html=True)
            region_options = ["Pilih wilayah"] + df.sort_values("skor_kerawanan", ascending=False)["nama_wilayah"].tolist()
            chosen_region = st.selectbox("Cari/pilih kabupaten/kota", region_options)

            if chosen_region != "Pilih wilayah":
                row = df[df["nama_wilayah"] == chosen_region].iloc[0]
            elif map_response and map_response.get("last_object_clicked"):
                st.info("Klik poligon pada peta untuk memilih wilayah.")
                row = None
            else:
                row = df.sort_values("skor_kerawanan", ascending=False).iloc[0]

            if row is not None:
                st.session_state["selected_region_code"] = row["kode_wilayah"]
                st.markdown(f"### {row['nama_wilayah']}")
                st.caption(row["provinsi"])
                c1, c2 = st.columns(2)
                c1.metric("Skor risiko", f"{row['skor_kerawanan']:.1f}")
                c2.metric("RTH", f"{row['rth_persen']:.1f}%")
                c3, c4 = st.columns(2)
                c3.metric("Prediksi", f"{row['prediksi_dampak']:.1f}")
                c4.metric("Klaster", row["klaster"])
                st.markdown("**Rekomendasi utama**")
                st.write(get_priority_recommendation(row["prioritas_svm"], row["jenis_bencana_dominan"]))

            st.markdown("**Peringkat Teratas**")
            fig = plot_top_risk(df, 8)
            st.pyplot(fig)
            plt.close(fig)

with tab2:
    st.markdown('<div class="section-heading">Segmentasi Wilayah K-Means</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.35, 1])
    with c1:
        fig = plot_elbow_silhouette(model)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.metric("Jumlah Klaster Optimal", model["optimal_k"])
        st.metric("Silhouette Tertinggi", f"{max(model['silhouette']):.3f}")
        st.markdown("**Ringkasan profil klaster**")
        st.dataframe(model["cluster_profiles"], use_container_width=True)

    fig = plot_cluster_profiles(model)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Interpretasi**")
    for cluster, profile in model["cluster_profiles"].iterrows():
        mean_risk = profile["skor_kerawanan"]
        green = profile["rth_persen"]
        st.markdown(
            f"- **Klaster {cluster}:** skor kerawanan rata-rata {mean_risk:.1f}; "
            f"RTH rata-rata {green:.1f}%. "
            f"{get_cluster_recommendation(mean_risk, green)}"
        )

with tab3:
    st.markdown('<div class="section-heading">Hubungan Variabel Lingkungan dan Skor Kerawanan</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    metrics = model["regression_metrics"]
    m1.metric("R²", f"{metrics['R2']:.3f}")
    m2.metric("RMSE", f"{metrics['RMSE']:.3f}")
    m3.metric("MAE", f"{metrics['MAE']:.3f}")

    c1, c2 = st.columns(2)
    with c1:
        fig = plot_regression_scatter(df)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig = plot_coefficients(model)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Simulator What-If Green Infrastructure")
    sim_region = st.selectbox(
        "Wilayah simulasi",
        df.sort_values("skor_kerawanan", ascending=False)["nama_wilayah"].tolist(),
        key="sim_region",
    )
    sim_row = df[df["nama_wilayah"] == sim_region].iloc[0]
    additional_rth = st.slider(
        "Tambahan RTH/tutupan hijau (%)",
        0.0,
        30.0,
        5.0,
        0.5,
    )
    predicted, reduction = simulate_green_infrastructure(model, sim_row, additional_rth)
    s1, s2, s3 = st.columns(3)
    s1.metric("RTH Awal", f"{sim_row['rth_persen']:.1f}%")
    s2.metric("RTH Setelah Intervensi", f"{min(100, sim_row['rth_persen'] + additional_rth):.1f}%")
    s3.metric("Perubahan Skor Prediksi", f"{reduction:.2f}", delta=f"{predicted:.2f}")

with tab4:
    st.markdown('<div class="section-heading">Klasifikasi Prioritas SVM</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = plot_confusion_matrix(model)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig = plot_svm_metrics(model)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Metrik per kelas**")
    st.dataframe(model["svm_metrics"]["per_class"], use_container_width=True)

    st.subheader("Strategi Green Infrastructure")
    strategy_rows = []
    for priority in ["Prioritas Tinggi", "Prioritas Sedang", "Prioritas Rendah"]:
        for disaster in sorted(df["jenis_bencana_dominan"].unique()):
            strategy_rows.append({
                "Prioritas": priority,
                "Jenis Bencana": disaster,
                "Strategi Rekomendasi": get_priority_recommendation(priority, disaster),
            })
    st.dataframe(pd.DataFrame(strategy_rows), use_container_width=True)

    st.subheader("Peringkat Wilayah")
    table = df[[
        "provinsi", "nama_wilayah", "jenis_bencana_dominan",
        "skor_kerawanan", "rth_persen", "prediksi_dampak",
        "klaster", "prioritas_svm",
    ]].sort_values(["prioritas_svm", "skor_kerawanan"], ascending=[True, False])
    search = st.text_input("Cari provinsi atau kabupaten/kota")
    if search:
        mask = (
            table["provinsi"].str.contains(search, case=False, na=False)
            | table["nama_wilayah"].str.contains(search, case=False, na=False)
        )
        table = table[mask]
    st.dataframe(table, use_container_width=True)
    st.download_button(
        "Unduh tabel hasil CSV",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_analisis_green_infrastructure.csv",
        mime="text/csv",
    )

with tab5:
    with st.container(border=True):
        st.markdown('<div class="section-heading">Green Risk Assistant</div>', unsafe_allow_html=True)
        st.caption(
            "Tanyakan tentang wilayah, prioritas, RTH, atau strategi Green Infrastructure. "
            "Jawaban selalu menggunakan filter dashboard yang sedang aktif."
        )

        quick_prompts = [
            "Daerah mana saja yang masuk Prioritas Tinggi?",
            "Bagaimana pengaruh RTH terhadap skor kerawanan?",
            "Rekomendasi Green Infrastructure untuk banjir",
            "Berapa rata-rata RTH pada wilayah terpilih?",
        ]
        prompt_columns = st.columns(2)
        for index, quick_prompt in enumerate(quick_prompts):
            with prompt_columns[index % 2]:
                if st.button(
                    quick_prompt,
                    key=f"green_risk_quick_prompt_{index}",
                    use_container_width=True,
                ):
                    st.session_state["green_risk_pending_prompt"] = quick_prompt

        chat_history = st.session_state.setdefault("green_risk_chat_history", [])
        for message in chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        typed_prompt = st.chat_input(
            "Tulis pertanyaan analisis...",
            key="green_risk_chat_input",
        )
        pending_prompt = st.session_state.pop("green_risk_pending_prompt", None)
        prompt = typed_prompt or pending_prompt
        if prompt:
            chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            secret_key = str(configured_gemini_key or "").strip()
            manual_key = str(entered_gemini_key or "").strip()
            gemini_key = secret_key or manual_key
            offline_answer = answer_assistant_offline(prompt, df, model)

            with st.chat_message("assistant"):
                if gemini_key:
                    prior_messages = chat_history[-7:-1]
                    conversation = "\n".join(
                        f"{'Pengguna' if message['role'] == 'user' else 'Asisten'}: {message['content']}"
                        for message in prior_messages
                    )
                    conversation += f"\nPengguna: {prompt}"
                    context = build_assistant_context(
                        df,
                        model,
                        selected_province,
                        selected_disaster,
                    )
                    try:
                        with st.spinner("Green Risk Assistant sedang menganalisis..."):
                            answer = ask_gemini(gemini_key, conversation, context)
                    except ImportError:
                        st.warning("Paket google-genai belum tersedia. Menampilkan jawaban offline.")
                        answer = offline_answer
                    except Exception as exc:
                        st.warning(
                            f"Gemini tidak dapat diakses ({type(exc).__name__}). "
                            "Menampilkan jawaban offline."
                        )
                        answer = offline_answer
                else:
                    st.caption("Mode offline aktif — tambahkan GEMINI_API_KEY untuk mengaktifkan Gemini.")
                    answer = offline_answer

                st.markdown(answer)
            chat_history.append({"role": "assistant", "content": answer})
