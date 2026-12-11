import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "emerald": "#10B981",
    "emerald_dark": "#059669",
    "sky": "#0EA5E9",
    "amber": "#F59E0B",
    "coral": "#F43F5E",
    "coral_dark": "#E11D48",
    "slate": "#475569",
}


def style_axis(ax):
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="both", alpha=0.16, color="#CBD5E1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    ax.tick_params(colors=COLORS["slate"])


def style_summary_axis(ax, title: str, grid_axis: str):
    ax.set_facecolor("none")
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#38BDF8", alpha=0.18, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors="#B8D7E8", labelsize=9)
    ax.set_title(title, color="#E6FBFF", fontsize=12, fontweight="bold", pad=14)
    ax.xaxis.label.set_color("#9BC8DA")
    ax.yaxis.label.set_color("#9BC8DA")
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def plot_priority_distribution(df: pd.DataFrame):
    order = ["Prioritas Tinggi", "Prioritas Sedang", "Prioritas Rendah"]
    counts = df["prioritas_svm"].value_counts().reindex(order, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("none")
    fig.patch.set_alpha(0)
    colors = ["#FB7185", "#FBBF24", "#22D3EE"]
    values = counts.to_numpy()
    total = int(values.sum())
    wedges, _, _ = ax.pie(
        values,
        startangle=90,
        counterclock=False,
        colors=colors,
        autopct=lambda percent: f"{percent:.0f}%" if percent >= 5 else "",
        pctdistance=0.78,
        textprops={"color": "#E6FBFF", "fontsize": 9, "fontweight": "bold"},
        wedgeprops={"width": 0.3, "edgecolor": "#0B1930", "linewidth": 2},
    )
    ax.text(0, 0.06, f"{total:,}", ha="center", va="center", color="#FFFFFF", fontsize=20, fontweight="bold")
    ax.text(0, -0.16, "wilayah", ha="center", va="center", color="#9BC8DA", fontsize=9)
    ax.set_title("Komposisi Prioritas Penanganan", color="#E6FBFF", fontsize=12, fontweight="bold", pad=14)
    legend_labels = [
        f"{label} · {int(value):,} ({value / total:.0%})" if total else f"{label} · 0"
        for label, value in zip(order, values)
    ]
    legend = ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.92, 0.5),
        frameon=False,
        fontsize=8,
    )
    for label in legend.get_texts():
        label.set_color("#C8E1EF")
    fig.tight_layout()
    return fig


def plot_annual_disaster_trend(df: pd.DataFrame):
    year_columns = [column for column in df.columns if str(column).isdigit()]
    yearly_totals = df[year_columns].sum()
    years = [int(year) for year in yearly_totals.index]
    values = yearly_totals.to_numpy()

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("none")
    fig.patch.set_alpha(0)
    style_summary_axis(ax, "Kejadian tercatat per tahun", "y")
    ax.plot(years, values, color="#22D3EE", linewidth=10, alpha=0.10, zorder=2)
    ax.plot(years, values, color="#22D3EE", linewidth=5, alpha=0.24, zorder=2)
    ax.plot(
        years,
        values,
        marker="o",
        markersize=8,
        markerfacecolor="#0B1930",
        markeredgecolor="#CFFAFE",
        markeredgewidth=2.5,
        color="#22D3EE",
        linewidth=2.8,
        zorder=4,
    )
    ax.fill_between(years, values, min(values) * 0.9, color="#06B6D4", alpha=0.12)
    for year, value in zip(years, values):
        ax.annotate(
            f"{value:,.0f}",
            (year, value),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            color="#E6FBFF",
            fontsize=8,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0C263B", "edgecolor": "#164E63", "linewidth": 0.6},
        )
    ax.set_xticks(years)
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Jumlah kejadian tercatat")
    ax.set_ylim(min(values) * 0.88, max(values) * 1.16)
    fig.tight_layout()
    return fig


def plot_top_disaster_events(df: pd.DataFrame, limit: int = 10):
    top = df.nlargest(limit, "total_kejadian").sort_values("total_kejadian")
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("none")
    fig.patch.set_alpha(0)
    style_summary_axis(ax, f"{len(top)} kabupaten/kota dengan kejadian terbanyak", "x")
    y_positions = np.arange(len(top))
    values = top["total_kejadian"].to_numpy()
    ax.barh(y_positions + 0.08, values, color="#06283E", height=0.58, zorder=2)
    colors = ["#0E7490", "#0891B2", "#06B6D4", "#22D3EE", "#38BDF8", "#60A5FA", "#818CF8", "#A78BFA", "#F97316", "#FBBF24"]
    bars = ax.barh(
        y_positions,
        values,
        color=colors[-len(top):],
        edgecolor="#A5F3FC",
        linewidth=0.35,
        height=0.52,
        zorder=3,
    )
    ax.set_yticks(y_positions, top["nama_wilayah"])
    ax.bar_label(bars, fmt="%.0f", padding=6, color="#E6FBFF", fontsize=8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Total kejadian tercatat (2020–2024)")
    ax.set_xlim(0, max(float(top["total_kejadian"].max()) * 1.18, 1))
    fig.tight_layout()
    return fig


def plot_top_risk(df: pd.DataFrame, limit: int = 12):
    top = df.sort_values("skor_kerawanan", ascending=False).head(limit)
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#FFFFFF")
    ax.barh(top["nama_wilayah"], top["skor_kerawanan"], color=COLORS["emerald_dark"])
    style_axis(ax)
    ax.invert_yaxis()
    ax.set_title(f"{limit} Wilayah dengan Skor Kerawanan Tertinggi")
    ax.set_xlabel("Skor kerawanan")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_elbow_silhouette(model: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor("#FFFFFF")
    ks = model["cluster_range"]
    axes[0].plot(ks, model["elbow"], marker="o", color=COLORS["emerald_dark"], linewidth=2)
    style_axis(axes[0])
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Jumlah klaster")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.25)

    axes[1].plot(ks, model["silhouette"], marker="o", color=COLORS["sky"], linewidth=2)
    axes[1].axvline(model["optimal_k"], color=COLORS["coral"], linestyle="--", label="Optimal")
    style_axis(axes[1])
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Jumlah klaster")
    axes[1].set_ylabel("Silhouette")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    return fig


def plot_cluster_profiles(model: dict):
    profiles = model["cluster_profiles"]
    normalized = profiles / profiles.max().replace(0, 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#FFFFFF")
    normalized.plot(kind="bar", ax=ax, color=["#10B981", "#0EA5E9", "#F59E0B", "#F43F5E", "#6366F1", "#14B8A6"][:len(normalized.columns)])
    style_axis(ax)
    ax.set_title("Profil Relatif Karakteristik Tiap Klaster")
    ax.set_xlabel("Klaster")
    ax.set_ylabel("Nilai ternormalisasi")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Fitur", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_regression_scatter(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#FFFFFF")
    ax.scatter(df["skor_kerawanan"], df["prediksi_dampak"], alpha=0.60, color=COLORS["sky"], edgecolors="#FFFFFF", linewidths=.4)
    low, high = df["skor_kerawanan"].min(), df["skor_kerawanan"].max()
    ax.plot([low, high], [low, high], "--", color=COLORS["coral_dark"], label="Ideal")
    style_axis(ax)
    ax.set_title("Skor Aktual vs Prediksi Dampak")
    ax.set_xlabel("Skor aktual")
    ax.set_ylabel("Prediksi dampak")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_coefficients(model: dict):
    features = model["regression_features"]
    coefficients = model["regression"].coef_
    order = np.argsort(np.abs(coefficients))
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#FFFFFF")
    colors = [COLORS["emerald_dark"] if c >= 0 else COLORS["coral_dark"] for c in coefficients[order]]
    ax.barh(np.array(features)[order], coefficients[order], color=colors)
    style_axis(ax)
    ax.axvline(0, color="#334155", linewidth=0.8)
    ax.set_title("Koefisien Linear Regression")
    ax.set_xlabel("Pengaruh terhadap skor")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(model: dict):
    metrics = model["svm_metrics"]
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#FFFFFF")
    im = ax.imshow(metrics["confusion_matrix"], cmap="RdYlGn")
    labels = metrics["labels"]
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix SVM")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, metrics["confusion_matrix"][i, j], ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_svm_metrics(model: dict):
    metrics = model["svm_metrics"]
    names = ["Accuracy", "Precision", "Recall", "F1"]
    values = [metrics[name] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.bar(names, values, color=[COLORS["emerald_dark"], COLORS["sky"], COLORS["amber"], COLORS["coral"]])
    style_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_title("Metrik Evaluasi SVM")
    ax.set_ylabel("Skor")
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(values):
        ax.text(i, value + 0.02, f"{value:.2f}", ha="center")
    fig.tight_layout()
    return fig
