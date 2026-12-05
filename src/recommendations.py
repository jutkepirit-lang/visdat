CLUSTER_STRATEGIES = {
    "tinggi": "Prioritaskan hutan kota, kebun hujan, vegetasi penahan lereng, dan taman resapan.",
    "sedang": "Bangun jalur hijau sempadan sungai/pesisir dan perluas ruang terbuka permeabel.",
    "rendah": "Pertahankan tutupan hijau, lakukan pemantauan, dan restorasi koridor ekologi.",
}


def get_priority_recommendation(priority: str, disaster_type: str) -> str:
    disaster = str(disaster_type).lower()
    if "banjir" in disaster:
        base = "Taman resapan, bioretensi, dan restorasi daerah aliran sungai."
    elif "longsor" in disaster:
        base = "Revegetasi lereng, vetiver, terasering hijau, dan pencegah erosi."
    elif "kelautan" in disaster or "abrasi" in disaster:
        base = "Mangrove, dune restoration, dan jalur hijau pesisir."
    elif "kering" in disaster:
        base = "Hutan kota skala mikro, penampungan air hujan, dan vegetasi tahan kekeringan."
    else:
        base = "Koridor hijau perkotaan, canopy trees, dan ruang terbuka permeabel."

    if priority == "Prioritas Tinggi":
        return f"{base} Implementasi segera pada zona paparan tertinggi."
    if priority == "Prioritas Sedang":
        return f"{base} Terapkan bertahap bersama peningkatan RTH terencana."
    return f"{base} Pertahankan ekosistem dan lakukan pemantauan berkala."


def get_cluster_recommendation(risk: float, green_pct: float) -> str:
    if risk >= 58 or green_pct < 15:
        return CLUSTER_STRATEGIES["tinggi"]
    if risk >= 35:
        return CLUSTER_STRATEGIES["sedang"]
    return CLUSTER_STRATEGIES["rendah"]
