from html import escape
from math import sqrt
from typing import Dict

import folium
import pandas as pd


LAYER_COLORS = {
    "TINGGI": "#E11D48",
    "SEDANG": "#F59E0B",
    "RENDAH": "#10B981",
}


def build_folium_map(
    geojson: Dict,
    df: pd.DataFrame,
    active_layer: str,
    basemap: str,
    selected_code: str = "",
    selected_latlon=None,
) -> folium.Map:
    fmap = folium.Map(location=[-2.5, 118], zoom_start=5, tiles=None, control_scale=True)
    if basemap == "Esri World Topographic Map":
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri — Sources: Esri, HERE, Garmin, OpenStreetMap contributors",
            name="Esri World Topographic Map",
            max_zoom=19,
            overlay=False,
            control=True,
        ).add_to(fmap)
    else:
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri — Sources: Esri, HERE, Garmin, OpenStreetMap contributors",
            name="Esri World Street Map",
            max_zoom=19,
            overlay=False,
            control=True,
        ).add_to(fmap)

    lookup = df.set_index("kode_wilayah")
    cluster_colors = ["#0284C7", "#38BDF8", "#059669", "#F59E0B", "#F43F5E", "#6366F1", "#14B8A6"]

    def color_for_row(row):
        if active_layer == "Tingkat Kerawanan Bencana":
            score = float(row["skor_kerawanan"])
            return "#E11D48" if score >= 58 else "#F59E0B" if score >= 35 else "#10B981"
        elif active_layer == "Klaster K-Means":
            return cluster_colors[int(row["klaster"]) % len(cluster_colors)]
        elif active_layer == "Prediksi Dampak Linear Regression":
            score = float(row["prediksi_dampak"])
            return "#E11D48" if score >= 58 else "#F59E0B" if score >= 35 else "#10B981"
        else:
            priority = str(row["prioritas_svm"])
            return "#E11D48" if priority == "Prioritas Tinggi" else "#F59E0B" if priority == "Prioritas Sedang" else "#10B981"

    def style(feature):
        props = feature.get("properties", {})
        code = str(props.get("kode_wilayah", "")).strip()
        row = lookup.loc[code] if code in lookup.index else None
        if row is None:
            return {"fillColor": "#CBD5E1", "color": "#64748B", "weight": 0.7, "fillOpacity": 0.55}
        color = color_for_row(row)

        return {"fillColor": color, "color": "#475569", "weight": 0.8, "fillOpacity": 0.72}

    def highlight(feature):
        return {"weight": 2.2, "color": "#0F172A", "fillOpacity": 0.9}

    tooltip_fields = [
        "nama_wilayah", "provinsi", "skor_kerawanan", "rth_persen",
        "prediksi_dampak", "prioritas_svm",
    ]
    tooltip_aliases = [
        "Kab/Kota:", "Provinsi:", "Skor kerawanan:", "RTH (%):",
        "Prediksi dampak:", "Prioritas:",
    ]

    point_features = []
    boundary_features = []
    for feature in geojson.get("features", []):
        geometry_type = feature.get("geometry", {}).get("type")
        (point_features if geometry_type == "Point" else boundary_features).append(feature)

    if boundary_features:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": boundary_features},
            name=active_layer,
            style_function=style,
            highlight_function=highlight,
            tooltip=folium.GeoJsonTooltip(
                fields=[f for f in tooltip_fields if f in df.columns],
                aliases=[tooltip_aliases[tooltip_fields.index(f)] for f in tooltip_fields if f in df.columns],
                localize=True,
            ),
        ).add_to(fmap)

    if point_features:
        points_layer = folium.FeatureGroup(name="Titik kab/kota", show=True)
        for feature in point_features:
            props = feature.get("properties", {})
            code = str(props.get("kode_wilayah", "")).strip()
            if code not in lookup.index:
                continue
            row = lookup.loc[code]
            longitude, latitude = feature["geometry"]["coordinates"][:2]
            color = color_for_row(row)
            count = int(row["total_kejadian"])
            radius = 3.8 + min(3.2, sqrt(count) * 0.28)
            display_value = (
                f"{float(row['prediksi_dampak']):.1f}"
                if active_layer == "Prediksi Dampak Linear Regression"
                else f"{float(row['skor_kerawanan']):.1f}"
            )
            details = (
                f"<b>{escape(str(row['nama_wilayah']))}</b><br>"
                f"{escape(str(row['provinsi']))}<br>"
                f"Skor kerawanan: {float(row['skor_kerawanan']):.1f}<br>"
                f"Prioritas: {escape(str(row['prioritas_svm']))}<br>"
                f"Jumlah kejadian (2020–2024): {count}<br>"
                f"RTH: {float(row['rth_persen']):.1f}%<br>"
                f"Jenis dominan: {escape(str(row['jenis_bencana_dominan']))}"
            )
            tooltip = (
                f"<b>{escape(str(row['nama_wilayah']))}</b> · "
                f"Skor {display_value} · {count} kejadian"
            )
            folium.CircleMarker(
                location=[latitude, longitude],
                radius=radius,
                color="#FFFFFF",
                weight=1.2,
                fill=True,
                fill_color=color,
                fill_opacity=0.88,
                tooltip=folium.Tooltip(tooltip, sticky=True),
                popup=folium.Popup(details, max_width=280),
            ).add_to(points_layer)
        points_layer.add_to(fmap)

    if active_layer in {"Tingkat Kerawanan Bencana", "Prediksi Dampak Linear Regression"}:
        legend_items = [
            ("#E11D48", "Tinggi (≥58)"),
            ("#F59E0B", "Sedang (35–57)"),
            ("#10B981", "Rendah (<35)"),
        ]
    elif active_layer == "Kelas Prioritas SVM":
        legend_items = [
            ("#E11D48", "Prioritas Tinggi"),
            ("#F59E0B", "Prioritas Sedang"),
            ("#10B981", "Prioritas Rendah"),
        ]
    else:
        legend_items = [(color, f"Klaster {index}") for index, color in enumerate(cluster_colors)]

    legend_html = "".join(
        f'<div style="display:flex;align-items:center;gap:7px;margin:4px 0">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{color};display:inline-block"></span>'
        f'<span>{label}</span></div>'
        for color, label in legend_items
    )
    folium.Element(
        f"""
        <div style="position:fixed;bottom:24px;left:16px;z-index:9999;
                    background:rgba(255,255,255,.96);padding:11px 14px;
                    border:1px solid #DCE5E1;border-radius:12px;
                    box-shadow:0 3px 14px rgba(15,23,42,.16);
                    font:12px/1.35 Arial,sans-serif;color:#1F2937;max-width:210px">
            <strong>{escape(active_layer)}</strong>
            {legend_html}
            <div style="border-top:1px solid #E2E8F0;margin-top:8px;padding-top:7px;color:#64748B">
                Ukuran titik: makin besar = kejadian makin banyak<br>
                Titik koordinat: simulasi
            </div>
        </div>
        """
    ).add_to(fmap.get_root().html)

    folium.LayerControl(collapsed=False).add_to(fmap)
    if selected_latlon:
        folium.Marker(
            location=selected_latlon,
            popup=selected_code,
            icon=folium.Icon(color="green", icon="leaf"),
        ).add_to(fmap)
        fmap.location = list(selected_latlon)
        fmap.zoom_start = 8
    return fmap
