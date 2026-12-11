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
    plot_annual_disaster_trend,
    plot_top_risk,
    plot_top_disaster_events,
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
        model="gemini-3.5-flash",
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
    page_title="Pemetaan Bencana",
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
        --surface: #F1F6F2;
    }

    html, body, [class*="css"] {
        font-family: "Plus Jakarta Sans", "Inter", sans-serif;
    }

    .stApp {
        background:
            linear-gradient(rgba(232, 240, 234, .9), rgba(236, 243, 237, .93)),
            url("app/static/background-peta-bencana.png") center / cover fixed,
            #E8F0EA;
        color: var(--slate-950);
    }
    [data-testid="stHeader"] {
        display: none;
    }
    [data-testid="stMain"] .block-container {
        max-width: 1500px;
        padding: 5.5rem 2rem 3rem;
    }
    [data-testid="stTabs"] {
        padding: 18px;
        border: 1px solid rgba(226, 232, 240, .9);
        border-radius: 16px;
        background: rgba(237, 244, 238, .96);
        box-shadow: 0 12px 32px rgba(15, 23, 42, .1);
    }
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    .app-navbar {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 1000;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: clamp(10px, 1.4vw, 22px);
        box-sizing: border-box;
        width: 100%;
        padding: 8px max(1.25rem, calc((100vw - 1500px) / 2 + 2rem));
        margin: 0;
        border-bottom: 1px solid #D5E1D8;
        background: rgba(241, 246, 242, .98);
        box-shadow: 0 4px 18px rgba(15, 23, 42, .07);
        backdrop-filter: blur(14px);
    }
    .app-navbar .navbar-brand { color: #064E3B; }
    .app-navbar .navbar-links a { color: #475569 !important; }
    #landing-title, #national-summary, #dashboard-tabs, #risk-context-title { scroll-margin-top: 6rem; }
    .navbar-links {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
    }
    .navbar-links a {
        color: #475569 !important;
        padding: 9px 14px;
        border-radius: 999px;
        font-size: .86rem;
        font-weight: 700;
        text-decoration: none !important;
        transition: background-color .18s ease, color .18s ease, transform .18s ease;
    }
    .navbar-links a:hover {
        color: #047857 !important;
        background: #ECFDF5;
        transform: translateY(-1px);
    }
    .navbar-brand {
        display: flex;
        align-items: center;
        white-space: nowrap;
    }
    .navbar-brand img {
        display: block;
        width: 116px;
        height: 100px;
        object-fit: contain;
    }
    .navbar-institution {
        display: flex;
        align-items: center;
        gap: 9px;
        padding-left: 18px;
        border-left: 1px solid #D5E1D8;
        color: #0F172A;
    }
    .navbar-institution img {
        display: block;
        width: 44px;
        height: 44px;
        padding: 4px;
        border: 1px solid #C9D9CE;
        border-radius: 50%;
        background: #0F2D4D;
        object-fit: contain;
    }
    .navbar-cta {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        padding: 10px 15px;
        border-radius: 999px;
        background: #0F2D4D;
        color: #FFFFFF !important;
        font-size: .82rem;
        font-weight: 800;
        text-decoration: none !important;
        white-space: nowrap;
        transition: background-color .18s ease, transform .18s ease;
    }
    .navbar-cta:hover {
        background: #16466D;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }
    .st-key-landing-hero {
        position: relative;
        isolation: isolate;
        box-sizing: border-box;
        width: 100%;
        min-height: 560px;
        margin: -.5rem 0 28px;
        padding: clamp(44px, 7vw, 82px) 24px 42px;
        overflow: visible;
        background: transparent;
        box-shadow: none;
    }
    .st-key-landing-hero::before {
        position: absolute;
        z-index: -1;
        top: 0;
        bottom: 0;
        left: 50%;
        width: 100vw;
        transform: translateX(-50%);
        background:
            linear-gradient(180deg, rgba(7, 23, 44, .36) 0%, rgba(7, 23, 44, .34) 48%, rgba(7, 23, 44, .72) 100%),
            url("app/static/background-peta-bencana.png") center 48% / cover,
            #07172C;
        content: "";
        box-shadow: inset 0 -1px 0 rgba(255, 255, 255, .2);
    }
    .landing-hero-copy {
        max-width: 1000px;
        margin: 0 auto;
        text-align: center;
    }
    .landing-kicker {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 7px 11px;
        border: 1px solid rgba(167, 243, 208, .32);
        border-radius: 999px;
        background: rgba(15, 35, 62, .58);
        color: #A7F3D0;
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .landing-title {
        max-width: 1000px;
        margin: 22px auto 16px;
        color: #FFFFFF !important;
        font-size: clamp(2.8rem, 6.2vw, 5.1rem);
        font-weight: 800;
        line-height: 1.02;
        letter-spacing: -.055em;
        text-shadow: 0 4px 24px rgba(2, 10, 25, .28);
    }
    .landing-title-accent {
        background: linear-gradient(90deg, #67E8F9, #A7F3D0 72%, #FDE68A);
        background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .landing-copy {
        max-width: 760px;
        margin: 0 auto 24px;
        color: #F1F5F9 !important;
        font-size: clamp(.98rem, 1.35vw, 1.12rem);
        line-height: 1.7;
        text-shadow: 0 2px 10px rgba(2, 10, 25, .48);
    }
    .landing-stats {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 10px;
        margin: 0 auto 22px;
    }
    .landing-stat {
        display: flex;
        align-items: center;
        gap: 8px;
        min-width: 0;
        padding: 9px 14px;
        border: 1px solid rgba(203, 213, 225, .25);
        border-radius: 999px;
        background: rgba(15, 35, 62, .62);
        color: #D7E4F3;
        font-size: .76rem;
        backdrop-filter: blur(8px);
    }
    .landing-stat strong {
        color: #FFFFFF;
        font-size: .88rem;
    }
    .landing-actions {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .landing-cta {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        padding: 11px 16px;
        border-radius: 999px;
        background: #14B8A6;
        color: #064E3B !important;
        font-size: .88rem;
        font-weight: 800;
        text-decoration: none !important;
        box-shadow: 0 8px 20px rgba(20, 184, 166, .2);
        transition: background-color .18s ease, transform .18s ease;
    }
    .landing-cta:hover {
        background: #5EEAD4;
        transform: translateY(-1px);
    }
    .landing-cta-secondary {
        display: inline-flex;
        align-items: center;
        padding: 10px 16px;
        border: 1px solid rgba(226, 232, 240, .48);
        border-radius: 999px;
        background: rgba(15, 35, 62, .5);
        color: #FFFFFF !important;
        font-size: .88rem;
        font-weight: 750;
        text-decoration: none !important;
        transition: background-color .18s ease, border-color .18s ease;
    }
    .landing-cta-secondary:hover {
        border-color: rgba(167, 243, 208, .8);
        background: rgba(15, 118, 110, .35);
    }
    .st-key-landing-hero [data-testid="stLayoutWrapper"] {
        display: flex;
        align-items: center;
        width: 100%;
    }
    .st-key-landing-hero [data-testid="stPopover"] {
        width: fit-content;
        margin-top: 16px;
    }
    .st-key-landing-hero [data-testid="stPopover"] button {
        min-width: 132px;
        border: 0;
        border-radius: 999px;
        background: #DDECE1 !important;
        color: #064E3B !important;
        font-weight: 800;
    }
    .st-key-landing-hero [data-testid="stPopover"] button:hover {
        background: #D1FAE5 !important;
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--slate-200);
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, .04);
    }
    [data-testid="stMetric"]:hover {
        border-color: #CBD5E1;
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
        display: flex;
        gap: 4px;
        padding: 4px;
        margin-bottom: 16px;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        background: #E8F0EA;
        width: 100%;
        max-width: 100%;
        overflow-x: auto;
        scrollbar-width: thin;
    }
    [data-testid="stTabs"] button[role="tab"] {
        border: 0;
        border-radius: 8px;
        padding: 9px 12px;
        color: var(--slate-600);
        background: transparent;
        flex: 1 0 auto;
        justify-content: center;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #FFFFFF !important;
        background: #047857 !important;
        font-weight: 800;
    }
    [data-testid="stTabs"] [role="tab"]:hover { background: #ECFDF5; color: #047857; }
    [data-testid="stTabs"] [aria-selected="true"]:hover { background: #047857; color: #FFFFFF; }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--slate-200);
        border-radius: 12px;
        overflow: hidden;
        background: #F1F6F2;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        background: #EEF4EF !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, .04) !important;
        padding: 16px;
    }
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
        border-radius: 8px;
        font-weight: 650;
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
    :focus-visible {
        outline: 3px solid #0F766E !important;
        outline-offset: 2px !important;
        border-radius: 4px;
    }

    .risk-context {
        display: grid;
        grid-template-columns: minmax(0, .9fr) minmax(0, 1.1fr);
        align-items: center;
        gap: clamp(20px, 4vw, 56px);
        margin: 28px 0 18px;
        padding: 24px;
        border: 1px solid rgba(226, 232, 240, .9);
        border-radius: 16px;
        background: rgba(241, 246, 242, .96);
        box-shadow: 0 12px 32px rgba(15, 23, 42, .1);
        backdrop-filter: blur(12px);
    }
    .risk-kicker {
        color: #047857;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .risk-context h2 {
        margin: 7px 0 8px;
        color: #0F172A;
        font-size: clamp(1.35rem, 2.4vw, 1.9rem);
        line-height: 1.2;
    }
    .risk-context-copy {
        margin: 0;
        color: #475569;
        line-height: 1.6;
    }
    .risk-topics {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
    }
    .risk-topic {
        min-height: 130px;
        padding: 16px;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #059669;
        border-radius: 10px;
        background: rgba(232, 240, 234, .92);
        transition: opacity .45s ease, transform .45s ease, box-shadow .2s ease;
    }
    .risk-topic[data-reveal-pending="true"] {
        opacity: 0;
        transform: translateY(14px);
    }
    .risk-topic.is-visible {
        opacity: 1;
        transform: translateY(0);
    }
    .risk-topic:hover {
        box-shadow: 0 8px 20px rgba(15, 23, 42, .08);
        transform: translateY(-3px);
    }
    .risk-topic-label {
        color: #047857;
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .risk-topic h3 {
        margin: 8px 0 5px;
        color: #0F172A;
        font-size: 1rem;
    }
    .risk-topic p {
        margin: 0;
        color: #475569;
        font-size: .85rem;
        line-height: 1.5;
    }
    .landing-data-note {
        margin: 0 0 20px;
        color: #475569;
        font-size: .78rem;
        line-height: 1.5;
    }
    .st-key-chat-bubble {
        position: fixed !important;
        right: 24px;
        bottom: 24px;
        z-index: 9999;
        width: 60px;
        height: 60px;
    }
    .st-key-chat-bubble [data-testid="stPopover"] {
        position: static !important;
        display: block;
        width: 60px;
        height: 60px;
    }
    .st-key-chat-bubble [data-testid="stPopover"] button {
        width: 60px;
        min-width: 60px;
        height: 60px;
        padding: 0;
        border: 0;
        border-radius: 50%;
        background: #047857 !important;
        color: #FFFFFF !important;
        font-size: 1.55rem;
        box-shadow: 0 8px 24px rgba(6, 78, 59, .28);
    }
    .st-key-chat-bubble [data-testid="stPopover"] button:hover {
        background: #065F46 !important;
    }
    [data-testid="stPopoverBody"] {
        width: min(390px, calc(100vw - 32px));
        max-height: min(72vh, 620px);
        overflow-y: auto;
    }
    .chat-popover-title {
        margin: 0;
        color: #0F172A;
        font-size: 1.1rem;
        font-weight: 800;
    }
    .section-heading {
        margin: 20px 0 12px;
        color: #0F172A;
        font-size: 1.05rem;
        font-weight: 800;
    }
    .analysis-note {
        margin: -4px 0 16px;
        color: #475569;
        font-size: .82rem;
        line-height: 1.5;
    }
    .st-key-analysis-chart-trend,
    .st-key-analysis-chart-regions,
    .st-key-analysis-chart-priority {
        overflow: hidden;
        padding: 14px 14px 4px;
        border: 1px solid rgba(203, 213, 225, .9);
        border-radius: 18px;
        background:
            linear-gradient(145deg, rgba(241, 246, 242, .97), rgba(221, 236, 225, .9));
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, .72),
            0 12px 30px rgba(15, 23, 42, .1);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        transition: border-color .2s ease, box-shadow .2s ease, transform .2s ease;
    }
    .st-key-analysis-chart-trend:hover,
    .st-key-analysis-chart-regions:hover,
    .st-key-analysis-chart-priority:hover {
        border-color: rgba(16, 185, 129, .45);
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, .95),
            0 16px 36px rgba(15, 23, 42, .14);
        transform: translateY(-2px);
    }
    #national-summary { scroll-margin-top: 1.25rem; }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 20px;
    }
    .kpi-card {
        position: relative;
        min-height: 112px;
        padding: 16px 18px;
        border: 1px solid rgba(226, 232, 240, .95);
        border-radius: 12px;
        background: rgba(241, 246, 242, .96);
        box-shadow: 0 8px 24px rgba(15, 23, 42, .08);
        backdrop-filter: blur(10px);
        overflow: hidden;
    }
    .kpi-card:hover {
        border-color: #CBD5E1;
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
        color: #475569;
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
    .kpi-detail {
        margin-top: 7px;
        color: #64748B;
        font-size: .72rem;
        font-weight: 600;
        line-height: 1.35;
    }
    .kpi-icon {
        position: absolute;
        right: 14px;
        top: 14px;
        display: grid;
        place-items: center;
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: var(--kpi-icon-bg);
        color: var(--kpi-icon);
        font-size: 1rem;
    }
    @media (max-width: 900px) {
        [data-testid="stMain"] .block-container { padding: 6.5rem 1.25rem 2rem; }
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .navbar-brand img { width: 96px; height: 82px; }
        .navbar-institution { gap: 7px; padding-left: 12px; }
        .navbar-institution img { width: 38px; height: 38px; }
        .navbar-links a { padding: 8px 10px; }
    }
    @media (max-width: 700px) {
        [data-testid="stMain"] .block-container { padding: 8.5rem 1rem 2rem; }
        .app-navbar {
            top: 0;
            left: 0;
            right: 0;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0 10px;
            padding: 3px 12px 6px;
            border-radius: 0;
        }
        .navbar-brand img { width: 86px; height: 74px; }
        .navbar-brand { order: 1; }
        .navbar-institution {
            order: 2;
            gap: 6px;
            padding-left: 0;
            border-left: 0;
        }
        .navbar-institution img { width: 32px; height: 32px; padding: 3px; }
        .navbar-links {
            order: 3;
            justify-content: center;
            width: 100%;
            gap: 2px;
            padding-top: 3px;
            border-top: 1px solid #E2E8F0;
        }
        .navbar-links a { padding: 6px 10px; font-size: .76rem; }
        .navbar-cta { display: none; }
        .st-key-landing-hero {
            min-height: 600px;
            margin-top: -1.75rem;
            padding: 78px 18px 34px;
        }
        .landing-title { font-size: clamp(2.35rem, 9.5vw, 3.6rem); }
        .landing-stats { gap: 8px; }
        .landing-stat { padding: 8px 11px; font-size: .7rem; }
        .risk-context { grid-template-columns: 1fr; gap: 16px; }
        [data-testid="stTabs"] [role="tablist"] { justify-content: flex-start; }
        [data-testid="stTabs"] button[role="tab"] { flex: 0 0 auto; }
        .st-key-chat-bubble { right: 16px; bottom: 16px; width: 56px; height: 56px; }
        .st-key-chat-bubble [data-testid="stPopover"],
        .st-key-chat-bubble [data-testid="stPopover"] button {
            width: 56px;
            min-width: 56px;
            height: 56px;
        }
    }
    @media (max-width: 450px) {
        .kpi-grid { grid-template-columns: 1fr; }
        .kpi-card { min-height: 96px; }
        .landing-title { font-size: clamp(2.15rem, 10vw, 2.8rem); }
        .risk-topics { grid-template-columns: 1fr; }
        .risk-topic { min-height: auto; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            transition-duration: .01ms !important;
        }
        .risk-topic[data-reveal-pending="true"] {
            opacity: 1;
            transform: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CSV_PATH = ROOT / "data" / "Jumlah-Kejadian-Bencana (1).csv"
DATA_DIR = ROOT / "data"
df_raw = load_disaster_dataset(str(CSV_PATH))
model = train_ml_models(df_raw)
geojson = load_real_geojson_or_generate(str(DATA_DIR))
geojson, _ = merge_geojson_data(geojson, model["df"])

province_options = ["Semua Provinsi"] + sorted(df_raw["provinsi"].unique())
disaster_options = ["Semua Jenis Bencana"] + sorted(df_raw["jenis_bencana_dominan"].unique())
layer_options = [
    "Tingkat Kerawanan Bencana",
    "Klaster K-Means",
    "Prediksi Dampak Linear Regression",
    "Kelas Prioritas SVM",
]

st.markdown(
    """
    <nav class="app-navbar" aria-label="Navigasi utama">
        <div class="navbar-brand">
            <img src="/app/static/green-risk-logo.png"
                 alt="Green Risk — Disaster Risk & Green Infrastructure Analytics">
        </div>
        <div class="navbar-links">
            <a href="#landing-title">Beranda</a>
            <a href="#national-summary">Data</a>
            <a href="#dashboard-tabs">Analisis</a>
        </div>
        <div class="navbar-institution" aria-label="Universitas Teknokrat Indonesia">
            <img src="/app/static/teknokrat-logo.png" alt="Logo Universitas Teknokrat Indonesia">
        </div>
        <a class="navbar-cta" href="#dashboard-tabs">
            Jelajahi peta <span aria-hidden="true">↗</span>
        </a>
    </nav>
    """,
    unsafe_allow_html=True,
)

with st.container(key="landing-hero"):
    st.markdown(
        f"""
        <div class="landing-hero-copy">
            <div class="landing-kicker">Indonesia • Kesiapsiagaan bencana</div>
            <h1 class="landing-title" id="landing-title">
                Jelajahi Kerawanan<br><span class="landing-title-accent">Bencana Indonesia</span>
            </h1>
            <p class="landing-copy">
                Lihat sebaran risiko dan data kejadian kabupaten/kota. Gunakan ringkasan
                dan peta interaktif untuk mengenali wilayah yang perlu diprioritaskan.
            </p>
            <div class="landing-stats">
                <div class="landing-stat">
                    <strong>{len(model['df']):,} wilayah</strong>
                    <span>dalam katalog analisis</span>
                </div>
                <div class="landing-stat">
                    <strong>{int((model['df']['prioritas_svm'] == 'Prioritas Tinggi').sum())} prioritas tinggi</strong>
                    <span>klasifikasi SVM</span>
                </div>
                <div class="landing-stat">
                    <strong>2020–2024</strong>
                    <span>periode data kejadian</span>
                </div>
            </div>
            <div class="landing-actions">
                <a class="landing-cta" href="#national-summary">
                    Lihat ringkasan <span aria-hidden="true">↓</span>
                </a>
                <a class="landing-cta-secondary" href="#dashboard-tabs">
                    Buka peta interaktif
                </a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.popover("Filter data", type="primary"):
        selected_province = st.selectbox(
            "Provinsi",
            province_options,
            key="province_filter",
        )
        selected_disaster = st.selectbox(
            "Jenis bencana dominan",
            disaster_options,
            key="disaster_filter",
        )
        active_layer = st.selectbox(
            "Lapisan peta analisis",
            layer_options,
            key="active_layer_filter",
        )

df = model["df"].copy()
if selected_province != "Semua Provinsi":
    df = df[df["provinsi"] == selected_province]
if selected_disaster != "Semua Jenis Bencana":
    df = df[df["jenis_bencana_dominan"] == selected_disaster]
if df.empty:
    st.warning("Tidak ada data untuk kombinasi filter yang dipilih. Silakan ubah filter Provinsi atau Jenis Bencana.")
    st.stop()

try:
    configured_gemini_key = st.secrets.get("GEMINI_API_KEY", "")
except st.errors.StreamlitSecretNotFoundError:
    configured_gemini_key = ""

st.markdown(
    """
    <section class="risk-context" aria-labelledby="risk-context-title">
        <div>
            <div class="risk-kicker">Konteks risiko Indonesia</div>
            <h2 id="risk-context-title">Beragam ancaman, satu tujuan: kesiapsiagaan.</h2>
            <p class="risk-context-copy">
                Letak Indonesia di kawasan aktif tektonik dan vulkanik, ditambah kondisi cuaca
                yang beragam, membuat profil ancaman tiap daerah berbeda. Pemetaan membantu
                melihat risiko dan menyusun prioritas mitigasi berbasis wilayah.
            </p>
        </div>
        <div class="risk-topics">
            <article class="risk-topic">
                <div class="risk-topic-label">Ancaman geologi</div>
                <h3>Gempa • Tsunami • Erupsi</h3>
                <p>Kenali paparan wilayah terhadap aktivitas bumi dan gunung api.</p>
            </article>
            <article class="risk-topic">
                <div class="risk-topic-label">Ancaman hidrometeorologi</div>
                <h3>Banjir • Longsor • Cuaca ekstrem</h3>
                <p>Perhatikan dampak hujan, kondisi lahan, dan lingkungan setempat.</p>
            </article>
        </div>
    </section>
    <p class="landing-data-note">
        Catatan data: dataset kejadian mencakup 2020–2024. Peta analisis menggunakan koordinat
        simulasi; variabel lingkungan dan kategori ancaman sebagian merupakan proksi, bukan
        pemantauan kejadian secara langsung.
    </p>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-heading" id="national-summary">Ringkasan Berdasarkan Filter Aktif</div>', unsafe_allow_html=True)

filter_context = f"{selected_province} · {selected_disaster}"
high_priority_count = int((df["prioritas_svm"] == "Prioritas Tinggi").sum())
kpi_values = [
    (
        "blue", "▦", "Kabupaten/Kota dalam Filter",
        f"{len(df):,}".replace(",", "."),
        filter_context,
    ),
    (
        "coral", "!", "Kabupaten/Kota Prioritas Tinggi",
        str(high_priority_count),
        f"hasil klasifikasi SVM · {len(df):,} wilayah dalam filter".replace(",", "."),
    ),
    (
        "emerald", "♣", "Rata-rata RTH",
        f"{df['rth_persen'].mean():.1f}%",
        "estimasi persentase tutupan hijau",
    ),
    (
        "amber", "◆", "Rata-rata Skor Kerawanan",
        f"{df['skor_kerawanan'].mean():.1f}",
        "skala komposit 0–100",
    ),
]
kpi_html = '<div class="kpi-grid">' + "".join(
    f'<div class="kpi-card {color}" title="{detail}">'
    f'<span class="kpi-icon">{icon}</span>'
    f'<div class="kpi-label">{label}</div>'
    f'<div class="kpi-value">{value}</div>'
    f'<div class="kpi-detail">{detail}</div>'
    f'</div>'
    for color, icon, label, value, detail in kpi_values
) + '</div>'
st.markdown(kpi_html, unsafe_allow_html=True)

st.markdown('<div class="section-heading">Analisis Kejadian Bencana</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="analysis-note">Chart kejadian memakai data historis 2020–2024 dan mengikuti '
    'filter wilayah aktif. Distribusi prioritas merupakan hasil klasifikasi SVM.</p>',
    unsafe_allow_html=True,
)
chart_left, chart_right = st.columns(2)
with chart_left:
    with st.container(key="analysis-chart-trend"):
        fig = plot_annual_disaster_trend(df)
        st.pyplot(fig)
        plt.close(fig)
with chart_right:
    with st.container(key="analysis-chart-regions"):
        fig = plot_top_disaster_events(df)
        st.pyplot(fig)
        plt.close(fig)

priority_chart, _ = st.columns(2)
with priority_chart:
    with st.container(key="analysis-chart-priority"):
        fig = plot_priority_distribution(df)
        st.pyplot(fig)
        plt.close(fig)

st.markdown('<div id="dashboard-tabs"></div>', unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Peta & Ringkasan",
    "◉ Analisis Klaster",
    "📈 Hubungan & Prediksi",
    "✅ Prioritas & Tata Ruang Hijau",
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

with st.container(key="chat-bubble").popover(
    "💬",
    help="Buka Green Risk Assistant",
    type="primary",
):
    st.markdown('<div class="chat-popover-title">Green Risk Assistant</div>', unsafe_allow_html=True)
    st.caption("Tanyakan tentang wilayah, prioritas, RTH, atau strategi mitigasi.")

    chat_history = st.session_state.setdefault("green_risk_chat_history", [])
    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    quick_prompts = [
        "Daerah mana yang prioritas tinggi?",
        "Apa pengaruh RTH terhadap risiko?",
        "Rekomendasi untuk banjir",
        "Berapa rata-rata RTH?",
    ]
    prompt_columns = st.columns(2)
    pending_prompt = None
    for index, quick_prompt in enumerate(quick_prompts):
        with prompt_columns[index % 2]:
            if st.button(
                quick_prompt,
                key=f"green_risk_quick_prompt_{index}",
                use_container_width=True,
            ):
                pending_prompt = quick_prompt

    with st.form("green_risk_chat_form", clear_on_submit=True):
        typed_prompt = st.text_input(
            "Pertanyaan",
            placeholder="Tulis pertanyaan analisis...",
            label_visibility="collapsed",
            key="green_risk_chat_message",
        )
        submitted = st.form_submit_button("Kirim", use_container_width=True)

    prompt = (typed_prompt.strip() if submitted else "") or pending_prompt
    if prompt:
        chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        gemini_key = str(configured_gemini_key or "").strip()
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

st.html(
    """
    <script>
    (() => {
        const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        const topics = document.querySelectorAll(".risk-topic:not(.is-visible)");
        if (reducedMotion || !("IntersectionObserver" in window)) {
            topics.forEach((topic) => topic.classList.add("is-visible"));
            return;
        }

        const observer = new IntersectionObserver((entries, currentObserver) => {
            entries.forEach((entry) => {
                if (!entry.isIntersecting) return;
                entry.target.classList.add("is-visible");
                entry.target.removeAttribute("data-reveal-pending");
                currentObserver.unobserve(entry.target);
            });
        }, { threshold: 0.15 });

        topics.forEach((topic, index) => {
            topic.dataset.revealPending = "true";
            topic.style.transitionDelay = `${index * 100}ms`;
            observer.observe(topic);
        });
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)
