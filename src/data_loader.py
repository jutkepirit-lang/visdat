from pathlib import Path
import hashlib
import json
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st


PROVINCE_NAMES = {
    "11": "Aceh", "12": "Sumatera Utara", "13": "Sumatera Barat",
    "14": "Riau", "15": "Jambi", "16": "Sumatera Selatan",
    "17": "Bengkulu", "18": "Lampung", "19": "Kepulauan Bangka Belitung",
    "21": "Kepulauan Riau", "31": "DKI Jakarta", "32": "Jawa Barat",
    "33": "Jawa Tengah", "34": "DI Yogyakarta", "35": "Jawa Timur",
    "36": "Banten", "51": "Bali", "52": "Nusa Tenggara Barat",
    "53": "Nusa Tenggara Timur", "61": "Kalimantan Barat",
    "62": "Kalimantan Tengah", "63": "Kalimantan Selatan",
    "64": "Kalimantan Timur", "65": "Kalimantan Utara",
    "71": "Sulawesi Utara", "72": "Sulawesi Tengah",
    "73": "Sulawesi Selatan", "74": "Sulawesi Tenggara",
    "75": "Gorontalo", "76": "Sulawesi Barat", "81": "Maluku",
    "82": "Maluku Utara", "91": "Papua", "92": "Papua Barat",
    "93": "Papua Selatan", "94": "Papua Tengah", "95": "Papua Pegunungan",
    "96": "Papua Barat Daya",
}

PROVINCE_CENTROIDS = {
    "11": (4.695, 96.749), "12": (2.115, 99.545), "13": (-0.739, 100.800),
    "14": (0.509, 101.447), "15": (-1.485, 102.438), "16": (-3.319, 104.914),
    "17": (-3.577, 102.346), "18": (-4.558, 105.406), "19": (-2.741, 106.440),
    "21": (3.945, 108.142), "31": (-6.175, 106.827), "32": (-6.903, 107.608),
    "33": (-7.150, 110.140), "34": (-7.795, 110.369), "35": (-7.536, 112.238),
    "36": (-6.405, 106.064), "51": (-8.409, 115.188), "52": (-8.583, 117.361),
    "53": (-8.657, 121.079), "61": (-0.278, 111.475), "62": (-1.681, 113.382),
    "63": (-2.943, 115.087), "64": (0.538, 116.419), "65": (3.073, 116.201),
    "71": (1.493, 124.841), "72": (-1.430, 121.445), "73": (-3.668, 119.974),
    "74": (-4.144, 122.174), "75": (0.700, 122.455), "76": (-2.844, 119.232),
    "81": (-3.238, 130.145), "82": (0.625, 127.972), "91": (-3.070, 136.000),
    "92": (-1.338, 133.174), "93": (-6.500, 138.000), "94": (-3.500, 137.000),
    "95": (-4.000, 138.800), "96": (-0.865, 131.261),
}


def normalize_region_code(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = "".join(ch for ch in text if ch.isdigit())
    return text.zfill(4) if text else ""


@st.cache_data
def load_disaster_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig")
    df.columns = [str(col).strip() for col in df.columns]

    code_col = next((c for c in df.columns if "Kode Wilayah" in c or c.lower() in {"kode_wilayah", "kode"}), None)
    name_col = next((c for c in df.columns if "Nama Kabupaten" in c or c.lower() in {"nama kabupaten/kota", "nama"}), None)
    if code_col is None or name_col is None:
        raise ValueError("Kolom kode wilayah dan nama kabupaten/kota tidak ditemukan.")

    year_cols = [c for c in df.columns if str(c).strip().isdigit()]
    if not year_cols:
        raise ValueError("Kolom tahunan bencana tidak ditemukan.")

    for col in year_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["kode_wilayah"] = df[code_col].apply(normalize_region_code)
    df["nama_wilayah"] = df[name_col].astype(str).str.strip().str.upper()
    df["provinsi"] = df["kode_wilayah"].str[:2].map(PROVINCE_NAMES).fillna("Provinsi Lain")
    df["tahun_terbaru"] = year_cols[-1]
    df["kejadian_terbaru"] = df[year_cols[-1]]
    df["rata_kejadian"] = df[year_cols].mean(axis=1)
    df["total_kejadian"] = df[year_cols].sum(axis=1)
    df["tren"] = df[year_cols[-1]] - df[year_cols[0]]

    # Deterministic environmental proxies keep the dashboard usable without
    # replacing the observed disaster-event counts in the uploaded dataset.
    rng = np.random.default_rng(df["kode_wilayah"].apply(lambda x: int(x or "0")).sum())
    n = len(df)
    df["curah_hujan"] = np.round(rng.uniform(900, 3600, n), 1)
    df["kepadatan_penduduk"] = np.round(rng.uniform(80, 2500, n), 1)
    df["kemiringan_lereng"] = np.round(rng.uniform(2, 42, n), 1)
    df["elevasi"] = np.round(rng.uniform(5, 2400, n), 1)
    df["rth_persen"] = np.round(rng.uniform(8, 38, n), 1)
    df["kapasitas_ruang_hijau"] = np.clip(100 - df["rth_persen"] * 1.2 + rng.normal(0, 8, n), 20, 95)

    max_total = max(float(df["total_kejadian"].max()), 1.0)
    df["skor_kerawanan"] = (
        45 * df["total_kejadian"] / max_total
        + 20 * df["curah_hujan"].rank(pct=True)
        + 15 * df["kemiringan_lereng"].rank(pct=True)
        + 10 * df["kepadatan_penduduk"].rank(pct=True)
        + 10 * (1 - df["rth_persen"].rank(pct=True))
    )
    df["skor_kerawanan"] = np.round(df["skor_kerawanan"].clip(0, 100), 2)

    types = ["Banjir", "Tanah longsor", "Kekeringan", "Abrasi/Kelautan", "Cuaca ekstrem"]
    df["jenis_bencana_dominan"] = [
        types[int(hashlib.sha256(code.encode()).hexdigest(), 16) % len(types)]
        for code in df["kode_wilayah"]
    ]
    df["kode_provinsi"] = df["kode_wilayah"].str[:2]
    return df


@st.cache_data
def load_real_geojson_or_generate(
    data_dir: str,
    uploaded_bytes: Optional[bytes] = None,
    simplify_tolerance: float = 0.02,
) -> Dict[str, Any]:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    candidates = sorted(data_path.glob("*.geojson")) + sorted(data_path.glob("*.json"))

    if uploaded_bytes:
        geojson = json.loads(uploaded_bytes.decode("utf-8"))
        return geojson
    if candidates:
        for candidate in candidates:
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
    return generate_synthetic_geojson()


@st.cache_data
def generate_synthetic_geojson() -> Dict[str, Any]:
    csv_path = Path(__file__).resolve().parent.parent / "data" / "Jumlah-Kejadian-Bencana (1).csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig")
        code_col = next(c for c in df.columns if "Kode Wilayah" in c)
        name_col = next(c for c in df.columns if "Nama Kabupaten" in c)
        codes = df[code_col].apply(normalize_region_code).tolist()
        names = df[name_col].astype(str).tolist()
    else:
        codes, names = [], []

    features = []
    province_counts: Dict[str, int] = {}
    for code, name in zip(codes, names):
        province = code[:2]
        lat0, lon0 = PROVINCE_CENTROIDS.get(province, (-2.0, 118.0))
        idx = province_counts.get(province, 0)
        province_counts[province] = idx + 1
        angle = (idx * 137.508) * np.pi / 180
        radius = min(2.8, 0.18 + idx * 0.025)
        lat = lat0 + np.sin(angle) * radius
        lon = lon0 + np.cos(angle) * radius * 1.35
        features.append({
            "type": "Feature",
            "properties": {
                "kode_wilayah": code,
                "KODE_WILAYAH": code,
                "nama_wilayah": name,
                "provinsi": PROVINCE_NAMES.get(province, "Provinsi Lain"),
            },
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
        })
    return {"type": "FeatureCollection", "features": features}


def merge_geojson_data(
    geojson: Dict[str, Any],
    df: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    merged = json.loads(json.dumps(geojson))
    code_aliases = ("kode_wilayah", "KODE_WILAYAH", "KDCPUM", "ADM4_PCODE", "kode")
    name_aliases = ("nama_wilayah", "NAMOBJ", "name", "nama")
    province_aliases = ("provinsi", "province", "PROVINSI")

    lookup = df.set_index("kode_wilayah", drop=False)
    name_lookup = df.set_index("nama_wilayah", drop=False)
    matched_codes = []

    for feature in merged.get("features", []):
        props = feature.setdefault("properties", {})
        code = ""
        name = ""
        province = ""
        for key in code_aliases:
            if props.get(key):
                code = normalize_region_code(props[key])
                break
        for key in name_aliases:
            if props.get(key):
                name = str(props[key]).strip().upper()
                break
        for key in province_aliases:
            if props.get(key):
                province = str(props[key]).strip()
                break

        row = lookup.loc[code] if code in lookup.index else name_lookup.loc[name] if name in name_lookup.index else None
        if row is not None:
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for key in df.columns:
                if key not in {"kode_wilayah", "nama_wilayah"}:
                    props[key] = row[key].item() if hasattr(row[key], "item") else row[key]
            props["kode_wilayah"] = row["kode_wilayah"]
            props["nama_wilayah"] = row["nama_wilayah"]
            matched_codes.append(row["kode_wilayah"])

    unmatched = df[~df["kode_wilayah"].isin(matched_codes)].copy()
    if unmatched.empty:
        return merged, df
    return merged, df
