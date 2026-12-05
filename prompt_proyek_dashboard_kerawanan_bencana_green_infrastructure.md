# Prompt Proyek: Pemetaan Kerawanan Bencana & Strategi Green Infrastructure Kabupaten/Kota di Indonesia

Bangun aplikasi web visualisasi data dan analitik geospasial berbasis **Python**, **Streamlit**, **Folium**, **GeoJSON**, dan **Matplotlib** dengan tampilan dashboard yang bersih, cerah, dan profesional untuk memetakan tingkat kerawanan bencana di seluruh kabupaten/kota di Indonesia serta mengaitkannya dengan strategi mitigasi **Green Infrastructure** melalui pendekatan **Machine Learning**.

---

## 1. Konteks & Tujuan Proyek
- **Cakupan wilayah:** Seluruh kabupaten/kota di Indonesia berbasis batas poligon **GeoJSON** (dengan pencocokan kunci kode wilayah BPS/Kemendagri atau kombinasi nama provinsi dan kabupaten/kota).
- **Tujuan utama:** Menyajikan peta choropleth/poligon GeoJSON interaktif di **Folium** dan grafik analitik menggunakan **Matplotlib** di dalam **Streamlit** guna mendukung perencanaan tata ruang hijau (*Green Infrastructure*) yang tepat sasaran dan berbasis data.

---

## 2. Tampilan UI/UX (Clean & Modern Dashboard — Tanpa Liquid Glass)
- Gunakan tata letak bawaan Streamlit (`st.set_page_config(layout="wide")`) dengan nuansa cerah dan bersih:
  - Latar belakang utama putih/abu-abu sangat muda (`#F8FAFC` / `#FFFFFF`), aksen hijau zamrud/teal (`#059669` / `#0D9488`) untuk elemen *Green Infrastructure*, serta warna semantik tegas untuk tingkat risiko/prioritas (merah untuk tinggi, oranye/kuning untuk sedang, hijau untuk rendah).
  - Gunakan komponen native Streamlit (`st.metric`, `st.tabs`, `st.sidebar`, `st.container(border=True)`, `st.dataframe`, `st.download_button`) agar rapi, mudah dibaca, dan responsif.
- **Basemap Folium:** Gunakan `CartoDB positron` sebagai default (dengan opsi `OpenStreetMap`) agar warna batas poligon kabupaten/kota menonjol jelas.
- **Grafik Matplotlib:** Gunakan gaya visual yang bersih, seragam, dan mudah dibaca dengan label sumbu yang jelas, grid halus, serta selalu panggil `plt.close(fig)` setelah merender grafik agar memori tetap terjaga.

---

## 3. Arsitektur & Komponen Machine Learning
1. **K-Means Clustering (Segmentasi Wilayah):**
   - Mengelompokkan kabupaten/kota ke dalam klaster berdasarkan karakteristik kerawanan bencana, paparan, dan kondisi lingkungan/tutupan hijau (RTH/NDVI, curah hujan, kepadatan penduduk, skor risiko).
   - Sertakan standardisasi fitur (`StandardScaler`), evaluasi jumlah klaster optimal menggunakan **Elbow Method** dan **Silhouette Score**, serta ringkasan profil tiap klaster.
2. **Linear Regression (Analisis Hubungan & Simulasi Dampak):**
   - Menganalisis hubungan dan memprediksi skor risiko/dampak bencana berdasarkan variabel lingkungan dan *Green Infrastructure* (persentase RTH/tutupan vegetasi, curah hujan, kepadatan penduduk, kemiringan lereng/elevasi, indeks kerawanan).
   - Sajikan metrik evaluasi (**R²**, **RMSE**, **MAE**) serta koefisien pengaruh tiap variabel.
   - Sertakan **Simulator "What-If Analysis"** berbasis slider Streamlit untuk memprediksi perubahan/penurunan skor risiko ketika persentase tutupan hijau/RTH ditingkatkan.
3. **Support Vector Machine / SVM (Klasifikasi Prioritas Penanganan):**
   - Mengklasifikasikan tingkat prioritas penanganan mitigasi *Green Infrastructure* (**Prioritas Tinggi**, **Prioritas Sedang**, **Prioritas Rendah**) berdasarkan fitur kerawanan, paparan, dan kapasitas/eksisting ruang hijau.
   - Sertakan scaling/tuning parameter atau kernel serta metrik evaluasi (**Accuracy**, **Precision**, **Recall**, **F1-Score**, dan **Confusion Matrix**).

---

## 4. Pengolahan GeoJSON, Peta Folium & Struktur Tab Streamlit
- **Pengolahan & Pencocokan GeoJSON:**
  - Muat file GeoJSON batas kabupaten/kota Indonesia dari folder `data/` (atau unggahan pengguna di sidebar Streamlit) dan gabungkan (`merge`) dengan hasil dataset & prediksi ML secara aman melalui normalisasi kode wilayah atau nama provinsi + kabupaten/kota.
  - Sederhanakan geometri poligon (`simplify`) bila file GeoJSON berukuran besar agar rendering Folium tetap cepat.
  - Sertakan pembangkit **GeoJSON & dataset sintetis kabupaten/kota Indonesia** sebagai *fallback* otomatis jika file asli belum tersedia di `data/`.
- **Peta Interaktif Folium (`streamlit-folium`):**
  - Render poligon GeoJSON menggunakan `folium.Map` dan `folium.GeoJson` (`style_function`, `highlight_function`, `folium.GeoJsonTooltip`, `folium.GeoJsonPopup`) dengan pilihan *layer* aktif:
    1. Tingkat Kerawanan Bencana
    2. Klaster K-Means
    3. Prediksi Dampak Linear Regression
    4. Kelas Prioritas SVM
  - Sinkronkan peta dengan filter di sidebar (provinsi, jenis bencana dominan, klaster, tingkat prioritas) serta dukung fokus/zoom ke wilayah terpilih.
- **KPI Cards & 4 Tab Analitik di Streamlit:**
  - **KPI Cards (`st.columns(4)`):** Total Kab/Kota Dianalisis, Wilayah Prioritas Tinggi (SVM), Rata-rata RTH / Tutupan Hijau (%), dan Rata-rata Skor Kerawanan.
  - **Tab 1 — Peta & Ringkasan Wilayah:** Peta Folium interaktif, grafik batang Matplotlib distribusi prioritas / peringkat teratas, serta panel detail wilayah terpilih dan rekomendasi *Green Infrastructure* utamanya.
  - **Tab 2 — Analisis Klaster (K-Means):** Grafik *Elbow Method* & *Silhouette Score* berdampingan (Matplotlib), grafik perbandingan karakteristik tiap klaster, serta interpretasi profil klaster.
  - **Tab 3 — Analisis Hubungan & Prediksi (Linear Regression):** *Scatter plot* dengan garis regresi (Matplotlib), grafik koefisien fitur, metrik R²/RMSE/MAE, serta simulator *What-If* berbasis slider penambahan RTH (%).
  - **Tab 4 — Klasifikasi Prioritas & Rekomendasi Tata Ruang Hijau (SVM):** *Heatmap Confusion Matrix* & grafik metrik evaluasi (Matplotlib), rekomendasi strategi *Green Infrastructure* per klaster/prioritas (misalnya: hutan kota, jalur hijau sempadan sungai/pesisir, taman resapan/bioretensi, vegetasi penahan lereng/mangrove), serta tabel peringkat wilayah lengkap dengan pencarian dan tombol unduh CSV.
- **Caching Performa:** Gunakan `@st.cache_data` untuk memuat/memproses GeoJSON dan dataset, serta `@st.cache_resource` untuk melatih/memuat model ML.

---

## 5. Struktur Folder & Instruksi Output di Antigravity
Susun proyek dengan struktur modular berikut:
- `app.py` — Entry point aplikasi Streamlit, layout utama, KPI cards, dan tab analitik.
- `src/data_loader.py` — Pemuatan & penyederhanaan GeoJSON, pencocokan kunci wilayah, serta generator *fallback* GeoJSON + dataset kabupaten/kota Indonesia.
- `src/ml_pipeline.py` — Preprocessing, K-Means, Linear Regression (termasuk fungsi simulasi *What-If*), SVM, dan evaluasi metrik.
- `src/map_builder.py` — Pembuatan objek `folium.Map`, layer GeoJSON, tooltip/popup, dan legenda.
- `src/charts.py` — Seluruh fungsi visualisasi grafik menggunakan **Matplotlib**.
- `src/recommendations.py` — Pemetaan strategi *Green Infrastructure* berdasarkan klaster dan kelas prioritas.
- `data/` — Direktori penyimpanan file GeoJSON batas kabupaten/kota dan dataset CSV.
- `requirements.txt` — Daftar dependensi (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `folium`, `streamlit-folium`, `geopandas`, `shapely`).

Berikan penjelasan alur kerja, kode lengkap yang bersih dan terdokumentasi di setiap file, serta langkah menjalankan aplikasi menggunakan perintah `streamlit run app.py`.