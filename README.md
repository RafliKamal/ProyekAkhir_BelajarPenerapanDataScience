# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)

* **Nama:** Muhamad Rafli Kamal
* **Email:** mraflikamal28@gmail.com
* **Id Dicoding:** m-rafli-kamal

## Business Understanding

**Jaya Jaya Institut** adalah institusi pendidikan tinggi yang berdiri sejak tahun 2000. Meskipun memiliki reputasi yang baik dan banyak meluluskan mahasiswa berprestasi, kampus ini masih menghadapi tantangan tingginya angka mahasiswa yang tidak menyelesaikan studi (*dropout*). Kondisi ini berdampak langsung pada kualitas luaran akademik, perencanaan kapasitas kelas, dan keberlanjutan institusi.

Oleh karena itu, manajemen kampus membutuhkan pemahaman yang mendalam berbasis data historis untuk mengetahui faktor-faktor yang berkontribusi terhadap *dropout* serta mampu mengidentifikasi mahasiswa yang berisiko lebih dini agar intervensi dan pendampingan dapat diberikan secara tepat sasaran.

### Permasalahan Bisnis

1. Berapa besar proporsi *dropout* aktual di Jaya Jaya Institut pada seluruh data maupun pada *cohort* mahasiswa yang status akhirnya sudah pasti (`Graduate` vs `Dropout`)?
2. Faktor finansial, demografis, program studi, dan performa akademik apa yang memiliki hubungan paling kuat dengan *dropout*?
3. Bagaimana memantau kondisi akademik dan profil risiko mahasiswa secara terstruktur?
4. Bagaimana mendeteksi dini mahasiswa yang berisiko tinggi agar pihak kampus dapat memprioritaskan bimbingan bagi mahasiswa aktif (`Enrolled`) secara efektif?

### Tujuan Proyek

1. Mengetahui dan mengukur proporsi *dropout* aktual di Jaya Jaya Institut secara menyeluruh maupun pada *cohort* yang status akhirnya telah pasti.
2. Mengidentifikasi faktor-faktor utama (finansial, demografis, program studi, dan akademik) yang paling berpengaruh terhadap risiko *dropout*.
3. Menyediakan pemantauan kondisi akademik dan profil risiko mahasiswa secara terstruktur bagi manajemen kampus.
4. Membantu staf akademik dalam memetakan dan memprioritaskan intervensi bagi mahasiswa aktif (`Enrolled`) yang berisiko tidak menyelesaikan studi.

### Cakupan Proyek

Untuk menjawab permasalahan bisnis dan mencapai tujuan di atas, proyek ini mencakup solusi teknis dan luaran berikut:

* **Eksplorasi & Audit Data (`notebook.ipynb`):** Pemeriksaan kualitas data, audit anomali pencatatan (`Course 171`, nilai `0,0`, ketidaksesuaian nama kolom target, dan kode tanpa kamus label lengkap), serta pengujian statistik (*Chi-Square* / Cramér's *V* dan *Point-Biserial Correlation*).
* **Pemodelan Klasifikasi Biner (`model/dropout_model.joblib`):** Pelatihan model `Dropout` (1) vs `Graduate` (0) pada *cohort resolved* (*n* = 3.630), perbandingan 5 skenario fitur, *benchmark* 5 algoritma baseline, *GridSearchCV* pada 3 model teratas, validasi silang *Repeated 5x5 Stratified CV*, kalibrasi probabilitas, analisis *threshold*, interpretasi *Odds Ratio*, dan simulasi skor risiko pada 794 mahasiswa `Enrolled`.
* **Business Dashboard (`students_dashboard.csv`, `m-rafli-kamal-dashboard.png`):** Ekspor dataset 4.424 baris × 38 kolom ke basis data PostgreSQL (**Supabase**, tabel `public."JayaInstitut"`) yang divisualisasikan menjadi dashboard interaktif **Metabase** (*Jaya Jaya Institut - Early Warning Dropout*).
* **Prototipe Aplikasi Web (`app.py`):** Aplikasi *Early Warning System* berbasis **Streamlit** yang sudah *live* dengan mode *Prediksi Individu*, *Screening Massal (CSV)*, serta tab *Tentang Model & Panduan*.
* **Visualisasi Siap Pakai (`figures/`):** Enam grafik beresolusi tinggi hasil eksekusi `notebook.ipynb`.

### Persiapan

* **Sumber Data:** *Predict Students' Dropout and Academic Success* (Realinho et al., 2021) — [data.csv](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/data.csv) (4.424 baris × 37 kolom, pemisah titik koma `;`).
* **Versi Environment Pelatihan & Validasi Model:**
  * Python `3.13.11`
  * `numpy==2.3.4`, `pandas==2.3.3`, `scipy==1.16.2`
  * `scikit-learn==1.5.2`, `joblib==1.5.2`
  * `matplotlib==3.10.7`, `seaborn==0.13.2`
  * `streamlit>=1.32.0`

**Setup Environment (Lokal):**

```bash
# 1. Masuk ke folder proyek
cd proyek_akhir_jaya_jaya_institut

# 2. Buat dan aktifkan virtual environment menggunakan Python 3.13
# Windows (PowerShell):
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# macOS / Linux:
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Penting:** Pertahankan versi Python `3.13`, `scikit-learn==1.5.2`, `numpy==2.3.4`, dan `joblib==1.5.2` sebagaimana tercantum di `requirements.txt` agar berkas `model/dropout_model.joblib` dapat dimuat ulang tanpa kendala kompatibilitas (seperti error `_RemainderColsList`).

## Ringkasan Temuan Data & Evaluasi Model

### 1. Distribusi Target & Audit Anomali

* **Seluruh data (*n* = 4.424):** `Graduate` **2.209** (49,93%), `Dropout` **1.421** (32,12%), `Enrolled` **794** (17,95%).
* **Cohort hasil akhir pasti (*n* = 3.630):** `Dropout` **1.421** (**39,15%**) dan `Graduate` **2.209** (**60,85%**).
* **Kualitas teknis:** 0 *missing value* dan 0 baris duplikat pada `data.csv`. Nama kolom target aktual adalah `Status`.
* **Anomali pencatatan utama:**
  * **Program studi kode `171` (*Animation and Multimedia Design*):** dari total 215 mahasiswa, **180 mahasiswa** tercatat mengambil **0 mata kuliah** di kedua semester (77 `Dropout`, 75 `Graduate`, 28 `Enrolled`). Perlu verifikasi mekanisme pencatatan unit kurikulum di SIAKAD.
  * **Sinyal nilai `0,0`:** dari **690 mahasiswa** yang mengambil MK tetapi rata-rata nilai Semester 2 sebesar `0,0`, sebanyak **650 `Dropout`**, 40 `Enrolled`, dan **0 `Graduate`**. Di Semester 1, dari **538 mahasiswa** bernilai `0,0`, sebanyak **493 `Dropout`**, 43 `Enrolled`, dan hanya 2 `Graduate`.

### 2. Faktor Finansial, Demografis, Program Studi, & Akademik

| Faktor (Cohort Resolved, *n* = 3.630) | Kelompok Risiko Tinggi | Dropout Rate | Kelompok Pembanding | Dropout Rate | Uji Asosiasi |
| :--- | :--- | :---: | :--- | :---: | :--- |
| Pembayaran SPP (`Tuition_fees_up_to_date`) | Menunggak (*n* = 486) | **94,03%** | Lancar (*n* = 3.144) | 30,66% | *V* = 0,441 (*p* < 1e-155) |
| Status Utang (`Debtor`) | Berutang (*n* = 413) | **75,54%** | Tidak Berutang (*n* = 3.217) | 34,47% | *V* = 0,266 (*p* < 1e-57) |
| Status Beasiswa (`Scholarship_holder`) | Non-Beasiswa (*n* = 2.661) | **48,37%** | Beasiswa (*n* = 969) | 13,83% | *V* = 0,312 (*p* < 1e-78) |
| Jenis Kelamin (`Gender`) | Laki-laki (*n* = 1.249) | **56,12%** | Perempuan (*n* = 2.381) | 30,24% | *V* = 0,251 (*p* < 1e-51) |
| Waktu Kuliah (`Daytime_evening_attendance`) | Malam (*n* = 408) | **50,74%** | Siang (*n* = 3.222) | 37,68% | *V* = 0,084 (*p* < 1e-6) |
| Tempat Tinggal (`Displaced`) | Lokal (*n* = 1.637) | **45,94%** | Merantau (*n* = 1.993) | 33,57% | *V* = 0,126 (*p* < 1e-13) |

* **Korelasi performa akademik terkuat (*Point-Biserial r* terhadap `Dropout`):** jumlah MK lulus Sem 2 (`r` = **-0,654**), rata-rata nilai Sem 2 (`r` = **-0,605**), jumlah MK lulus Sem 1 (`r` = **-0,555**), dan nilai Sem 1 (`r` = **-0,520**). Rata-rata mahasiswa `Dropout` hanya lulus **2,55 MK** (Sem 1) dan **1,94 MK** (Sem 2, median nilai **0,00**), dibanding `Graduate` yang lulus **6,23 MK** (Sem 1) dan **6,18 MK** (Sem 2).
* **Program studi (*V* = 0,349):** tingkat *dropout* tertinggi (sampel memadai) terjadi di *Informatics Engineering* (**86,8%**, *n* = 106), *Equinculture* (**65,0%**, *n* = 120), *Management (Evening)* (**63,6%**, *n* = 214), dan *Basic Education* (**59,9%**, *n* = 142). Tingkat terendah tercatat di *Nursing* (**17,7%**, *n* = 666) dan *Social Service* (**20,8%**, *n* = 313). *(Catatan: `Biofuel Production Technologies` 88,9% hanya memiliki `n = 9` pada cohort resolved sehingga tidak boleh digeneralisasi berlebihan.)*

### 3. Pemilihan Fitur & Pemodelan Machine Learning

Eksperimen 5 skenario fitur (5-Fold Stratified CV pada *Train Set*, *n* = 2.904) membuktikan bahwa **`Set 4` (13 fitur praktis)** menghasilkan performa tertinggi di seluruh metrik sekaligus paling ringkas untuk formulir Streamlit:

| Skenario Fitur | Jumlah Fitur | CV ROC-AUC | CV PR-AUC | CV F1 | CV Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Set 1: Semua Fitur | 36 | 0,9453 | 0,9425 | 0,8652 | 0,8991 |
| Set 2: Praktis Lengkap | 29 | 0,9469 | 0,9445 | 0,8714 | 0,9039 |
| Set 3: Ringkas UI | 17 | 0,9464 | 0,9451 | 0,8704 | 0,9036 |
| **Set 4: Super Ringkas UI (Terpilih)** | **13** | **0,9477** | **0,9464** | **0,8730** | **0,9060** |
| Set 5: Early Warning Sem 1 | 14 | 0,9302 | 0,9258 | 0,8447 | 0,8846 |

**Perbandingan 5 Model Baseline (5-Fold Stratified CV, 13 fitur):**

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | CV Recall | CV Precision | CV Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | **0,9477** | **0,9464** | **0,8730** | 0,8259 | 0,9260 | **0,9060** |
| Gradient Boosting | 0,9459 | 0,9442 | 0,8700 | **0,8276** | 0,9172 | 0,9032 |
| Random Forest | 0,9440 | 0,9395 | 0,8632 | 0,8083 | 0,9263 | 0,8998 |
| SVC - RBF | 0,9424 | 0,9428 | 0,8668 | 0,8127 | **0,9287** | 0,9022 |
| Extra Trees | 0,9339 | 0,9220 | 0,8545 | 0,8012 | 0,9157 | 0,8932 |

**Hasil *Hyperparameter Tuning* (`GridSearchCV`, 3 model teratas) & Evaluasi Hold-out Test (*n* = 726):**

| Model (Tuned) | Best 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 (t=0,50) | Test Recall | Test Precision | Test Accuracy | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (`C=1.0`, `lbfgs`)** | 0,9477 | **0,9765** | **0,9748** | **0,9171** | **0,9155** | 0,9187 | **0,9353** | 0,0506 |
| Gradient Boosting (`lr=0.1`, `depth=3`, `n=150`) | 0,9474 | 0,9748 | 0,9741 | 0,9133 | 0,9085 | 0,9181 | 0,9325 | **0,0504** |
| Random Forest (`depth=12`, `leaf=2`, `n=200`) | **0,9486** | 0,9733 | 0,9707 | 0,8995 | 0,8662 | **0,9354** | 0,9242 | 0,0577 |

`Logistic Regression (Tuned)` dipilih sebagai model final karena selisih CV ROC-AUC ketiga kandidat sangat tipis (≤ 0,0012), kalibrasi probabilitas sangat baik (*Brier score* 0,0506), interpretasi transparan melalui koefisien & *Odds Ratio*, serta ukuran berkas sangat ringan (\~5,2 KB).

**Estimasi Generalisasi Stabil (`Repeated 5x5 Stratified CV`, *n* = 3.630):**

* ROC-AUC: **0,9543 ± 0,0072** | PR-AUC: **0,9531 ± 0,0065**
* F1 (t=0,50): **0,8829 ± 0,0101** | Recall: **0,8355 ± 0,0167** | Precision: **0,9364 ± 0,0137** | Accuracy: **0,9133 ± 0,0071**

**Trade-off Threshold pada Hold-out Test (*n* = 726):**

* `t = 0,50` (seimbang): `TP=260`, `FN=24`, `FP=23`, `TN=419` (Recall 0,915, Precision 0,919, F1 0,917, Accuracy 0,935).
* `t = 0,30` (skrining dini): `TP=270`, `FN=14`, `FP=62`, `TN=380` (Recall 0,951, Precision 0,813, F1 0,877, Accuracy 0,895) — memangkas kasus *dropout* terlewat dari 24 menjadi 14.

**Audit Subgrup `Course 171` (0 MK tercatat, Test Set *n* = 34):** ROC-AUC **0,8500**, Accuracy **0,7353**, rata-rata prediksi **56,7%** vs aktual **41,2%** — tetap informatif namun perlu verifikasi manual ke SIAKAD (sudah diberi peringatan otomatis di `app.py`).

**Catatan Multikolinearitas pada Koefisien:** `Sem1_grade` vs `Sem2_grade` berkorelasi kuat (`r = 0,846`), begitu juga `Sem1_approved` vs `Sem2_approved` (`r = 0,916`). Karena itu koefisien positif pada `enrolled` dan `Sem1_grade` adalah efek kondisional ketika variabel pasangannya ditahan konstan; pada `app.py`, kontribusi pasangan tersebut digabungkan per kelompok agar tidak menyesatkan pengguna non-teknis.

### 4. Simulasi *Early Warning* pada 794 Mahasiswa Aktif (`Enrolled`)

* **Rendah (<30%):** 266 mahasiswa (33,50%)
* **Sedang (30–49%):** 153 mahasiswa (19,27%)
* **Tinggi (≥50%):** **375 mahasiswa (47,23%)**
* **Prioritas Kritis (≥70%, subset Tinggi):** **260 mahasiswa (32,75%)**

*(Catatan operasional: proporsi risiko tinggi pada cohort `Enrolled` cenderung lebih besar dari rata-rata historis karena sebagian mahasiswa aktif masih berada di tengah masa studi — gunakan skor sebagai urutan prioritas pendampingan, bukan vonis akhir.)*

## Business Dashboard

*Business Dashboard* **`Jaya Jaya Institut - Early Warning Dropout`** telah dibangun menggunakan **Metabase** (berjalan di container **Docker**) yang terhubung langsung ke basis data **PostgreSQL (Supabase)** pada tabel `public."JayaInstitut"` (hasil impor `students_dashboard.csv`, **4.424 baris × 38 kolom**). Nilai kosong hanya terdapat pada `Pass_Rate_Sem1_Pct` dan `Pass_Rate_Sem2_Pct` (masing-masing 180 baris) akibat pencatatan 0 MK terdaftar pada prodi kode `171` (*Animation and Multimedia Design*).

### Struktur Visualisasi Dashboard (11 Baris, 16 Kartu SQL)

 1. **Ringkasan KPI Eksekutif (Baris 1 — 5 kartu *Number*):** Total Mahasiswa (**4.424**), Total Dropout (**1.421**), Dropout Rate keseluruhan (**32,12%**), Mahasiswa Aktif / `Enrolled` (**794**), dan Mahasiswa Aktif Risiko Tinggi ≥50% (**375**, atau 47,23% dari mahasiswa aktif).
 2. **Distribusi Status & Profil Risiko (Baris 2 — 2 *Donut Chart*):**
    * *Distribusi Status Mahasiswa* (`n` = 4.424): `Graduate` **2.209** (49,93%), `Dropout` **1.421** (32,12%), `Enrolled` **794** (17,95%).
    * *Sebaran Kategori Risiko Mahasiswa Aktif* (`n` = 794): Tinggi ≥50% (**375** / 47,23%), Rendah <30% (**266** / 33,50%), Sedang 30–49% (**153** / 19,27%).
 3. **Kombinasi Status Utang & Beasiswa (Baris 3 — *Bar Chart*):** `Berutang | Non-Beasiswa` mencatat *dropout rate* **67,06%** (281/419), diikuti `Berutang | Penerima Beasiswa` **36,90%** (31/84), `Tidak Berutang | Non-Beasiswa` **34,62%** (1.006/2.906), dan terendah `Tidak Berutang | Penerima Beasiswa` **10,15%** (103/1.015).
 4. **Tingkat Dropout per Program Studi (Baris 4 — *Bar Chart*, 17 prodi):** Diurutkan dari *dropout rate* tertinggi ke terendah pada seluruh data (`Biofuel Production Technologies` **66,67%** \[8/12 — sampel kecil\], `Equinculture` **55,32%** \[78/141\], `Informatics Engineering` **54,12%** \[92/170\], `Management (Evening)` **50,75%** \[136/268\], hingga terendah `Nursing` **15,40%** \[118/766\]).
 5. **Status Pembayaran SPP (Baris 5 — *Bar Chart*):** `Menunggak` (**86,55%**, 457/528) vs `Lancar` (**24,74%**, 964/3.896).
 6. **Dropout Rate per Rentang Nilai Masuk (Baris 6 — *Bar Chart*):** `<115` (**43,03%**, 358/832), `115–129` (**31,22%**, 636/2.037), `130–144` (**27,19%**, 292/1.074), dan `145+` (**28,07%**, 135/481).
 7. **Rata-rata Performa Akademik per Status (Baris 7 — *Bar Chart*):** Membandingkan rata-rata `Pass_Rate_Sem1_Pct`, `Pass_Rate_Sem2_Pct`, nilai semester, dan jumlah MK lulus (`Graduate`: pass rate **93,50%** / **93,21%**; `Enrolled`: **71,35%** / **67,31%**; `Dropout`: **40,60%** / **31,01%**).
 8. **Dropout Rate per Kelompok Usia (Baris 8 — *Bar Chart*):** `17–19 thn` (**20,95%**), `20–22 thn` (**25,94%**), `23–26 thn` (**46,01%**), `27–35 thn` (**57,96%**), dan `>35 thn` (**53,06%**).
 9. **Dropout Rate per Waktu Kuliah & Gender (Baris 9 — *Bar Chart*):** `Malam | Laki-laki` (**55,62%**, 99/178), `Siang | Laki-laki` (**43,69%**, 602/1.378), `Malam | Perempuan` (**35,41%**, 108/305), dan `Siang | Perempuan` (**23,88%**, 612/2.563).
10. **Perbandingan Nilai Semester 2 (Baris 10 — *Bar Chart*):** Pada seluruh data (`n` = 4.424), kelompok `Nilai Sem 2 = 0,0` (**870** mahasiswa, termasuk 180 anomali 0 MK prodi `171`) mencatat **727 `Dropout` (83,56%)**, sedangkan `Nilai Sem 2 > 0,0` (3.554 mahasiswa) mencatat **694 `Dropout` (19,53%)**.
11. **Tabel Prioritas Intervensi Mahasiswa Aktif (Baris 11 — *Table*):** Menampilkan daftar **794 mahasiswa aktif** (`Is_Enrolled = 1`) lengkap dengan `Student_ID`, `Course_Name`, `Tuition_Fees_Label`, `Debtor_Label`, `Scholarship_Label`, `Pass Rate Sem 1 (%)`, `Pass Rate Sem 2 (%)`, `Nilai Sem 2`, `Probabilitas Dropout (%)`, dan `Predicted_Risk_Category`.

### Catatan Perbedaan Basis Perhitungan (Dashboard vs Uji Statistik EDA)

Agar angka pada tangkapan layar Metabase tidak membingungkan ketika dibandingkan dengan tabel uji statistik di atas, berikut perbedaan basis *denominator* yang digunakan:

| Indikator | Dashboard Metabase (Seluruh Populasi, *n* = 4.424) | Analisis EDA / Model (*Cohort Resolved*, *n* = 3.630) |
| :--- | :---: | :---: |
| Dropout Rate Keseluruhan | **32,12%** (1.421 / 4.424) | **39,15%** (1.421 / 3.630) |
| SPP Menunggak | **86,55%** (457 / 528) | **94,03%** (457 / 486) |
| Berutang | **62,03%** (312 / 503) | **75,54%** (312 / 413) |
| Non-Beasiswa | **38,71%** (1.287 / 3.325) | **48,37%** (1.287 / 2.661) |
| *Informatics Engineering* | **54,12%** (92 / 170) | **86,79%** (92 / 106) |
| *Nilai Sem 2 = 0,0* | **870** baris *(termasuk 180 anomali 0 MK prodi `171`)* | **690** baris *(khusus yang mengambil MK > 0)* |

> *Dashboard Metabase menampilkan seluruh mahasiswa termasuk 794 mahasiswa `Enrolled` agar tim akademik dapat memantau kondisi berjalan, sedangkan pemodelan dan uji statistik menggunakan cohort resolved (`Graduate` vs `Dropout`) karena status akhir mahasiswa `Enrolled` belum pasti.*

### Menjalankan Metabase secara Lokal (Docker)

Dashboard dibangun menggunakan image `metabase/metabase` di Docker dengan sumber data PostgreSQL (Supabase) tabel `public."JayaInstitut"` serta basis data internal Metabase yang diekspor ke berkas `metabase.db.mv.db`:

```bash
# Menjalankan container Metabase baru
docker run -d -p 3001:3000 --name metabase-jji metabase/metabase

# Mengekspor database internal Metabase (setelah selesai konfigurasi)
docker stop metabase-jji
docker cp metabase-jji:/metabase.db/metabase.db.mv.db ./
```

Setelah container berjalan, buka `http://localhost:3001`, login menggunakan kredensial berikut, lalu akses dashboard **`Jaya Jaya Institut - Early Warning Dropout`**:

* **Email:** `root@mail.com`
* **Password:** `root123`

## Menjalankan Sistem Machine Learning

Aplikasi **Streamlit** (`app.py`) menyediakan tiga tab utama:

1. **Prediksi Individu:** Formulir 13 input praktis untuk menghitung probabilitas *dropout*, klasifikasi tingkat risiko (`Rendah <30%`, `Sedang 30–49%`, `Tinggi ≥50%`), faktor utama yang sudah dikelompokkan per semester, peringatan verifikasi otomatis untuk prodi `171` (0 MK), serta rekomendasi tindak lanjut spesifik.
2. **Screening Massal (CSV):** Unggah `enrolled_students.csv` atau `data.csv` (deteksi otomatis delimiter `;` atau `,`, validasi kolom & nilai kosong), filter interaktif program studi & kategori risiko, grafik Top 10 prodi berisiko tinggi, dan unduh hasil prediksi (`hasil_prediksi_dropout.csv`). Tersedia pula tombol unduh contoh *template* CSV.
3. **Tentang Model & Panduan:** Ringkasan metodologi, tabel evaluasi `Repeated 5x5 CV` vs *Hold-out Test*, dan batasan penggunaan.

Pengaturan *threshold* di *sidebar* (`0,20`–`0,70`, default `0,50`) memungkinkan staf beralih antara mode **Skrining Dini** (`≤0,35`), **Seimbang** (`0,40–0,55`), dan **Presisi Tinggi** (`≥0,60`).

### Menjalankan Secara Lokal

```bash
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada alamat `http://localhost:8501`.

### Menjalankan Ulang Notebook

```bash
jupyter notebook notebook.ipynb
```

Seluruh sel di `notebook.ipynb` sudah dieksekusi lengkap beserta output teks, tabel, dan 6 grafik tertanam. Menjalankan ulang seluruh sel akan melatih ulang model, menyimpan `model/dropout_model.joblib`, serta mengekspor ulang `enrolled_students.csv` dan `students_dashboard.csv`.

### Deployment ke Streamlit Community Cloud

Prototipe *Early Warning System* sudah dipublikasikan dan dapat diakses secara langsung melalui:

* **Live App (Streamlit Community Cloud):** <https://proyekakhir-bpds-mraflikamal.streamlit.app>
* **Repositori GitHub:** <https://github.com/RafliKamal/ProyekAkhir_BelajarPenerapanDataScience>

Aplikasi dideploy dengan *main file path* `app.py` dan **Python version `3.13`** pada menu *Advanced settings* agar selaras dengan environment pelatihan model di `requirements.txt`.

## Conclusion

1. Dari **4.424 mahasiswa**, sebanyak **1.421 (32,12%)** mengalami *dropout* (`39,15%` pada *cohort resolved* *n* = 3.630).
2. Faktor paling kuat yang berkaitan dengan *dropout* adalah **performa kelulusan & nilai Semester 1–2** (`r` = -0,654 untuk MK lulus Sem 2), **tunggakan SPP** (**94,03%** pada *cohort resolved*; **86,55%** pada seluruh data), **status utang** (**75,54%** / **62,03%**), **ketiadaan beasiswa** (**48,37%** vs 13,83% *resolved*; **67,06%** pada kombinasi berutang tanpa beasiswa di seluruh data), **program studi** (*Informatics Engineering* 86,8%, *Equinculture* 65,0%, *Management (Evening)* 63,6%, *Basic Education* 59,9% pada *cohort resolved*), **gender** (laki-laki 56,12% vs perempuan 30,24%), dan **usia masuk** (rata-rata 26,07 thn pada `Dropout` vs 21,78 thn pada `Graduate`).
3. *Business Dashboard* Metabase (`m-rafli-kamal-dashboard.png`) dengan 16 kartu visualisasi terhubung langsung ke basis data PostgreSQL (`public."JayaInstitut"`) untuk memantau KPI utama, profil risiko finansial–akademik, dan daftar prioritas **794 mahasiswa aktif**.
4. Model **`Logistic Regression (Tuned)`** dengan **13 fitur praktis** memberikan estimasi generalisasi stabil (**Repeated 5x5 CV ROC-AUC `0,9543 ± 0,0072`**, **F1 `0,8829 ± 0,0101`**, **Accuracy `0,9133 ± 0,0071`**; *Hold-out Test* **ROC-AUC `0,9765`**, **Brier `0,0506`**), sangat ringan, dan sudah aktif di **Streamlit Community Cloud**.
5. Pada simulasi *early warning* terhadap **794 mahasiswa aktif (`Enrolled`)**, teridentifikasi **375 mahasiswa (47,23%)** dengan risiko tinggi (≥50%), termasuk **260 mahasiswa (32,75%)** pada prioritas kritis (≥70%).

### Rekomendasi Action Items

* **Protokol Keuangan Cepat:** Hubungi segera **42 mahasiswa `Enrolled` yang menunggak SPP** dan **90 mahasiswa berstatus *debtor*** dengan skema cicilan fleksibel atau relaksasi jadwal bayar sebelum tenggat registrasi semester berikutnya.
* **Triase Pendampingan Akademik Terarah:** Prioritaskan sesi konseling dosen wali dan *peer tutoring* pada **260 mahasiswa `Enrolled` berisiko kritis (≥70%)** terlebih dahulu, diikuti kelompok risiko tinggi lain (**375 mahasiswa ≥50%**) terutama yang gagal mempertahankan ≥60% MK lulus atau mencatat nilai rata-rata `0,0`.
* **Perluasan Skema Beasiswa & Dukungan Ekonomi:** Evaluasi perluasan bantuan biaya pendidikan tepat sasaran mengingat penerima beasiswa mencatat *dropout* **13,83%** dibandingkan **48,37%** pada mahasiswa non-beasiswa (*cohort resolved*).
* **Program Retensi Khusus Prodi & Kelas Malam:** Fokuskan evaluasi kurikulum, beban studi, dan fleksibilitas jadwal pada prodi dengan *dropout* tertinggi (*Informatics Engineering*, *Equinculture*, *Management (Evening)*, dan *Basic Education*) serta kelas malam (**50,74%** vs siang 37,68%) dan mahasiswa usia dewasa.
* **Audit Data SIAKAD (`Course 171`) & Early Warning Sem 1:** Lakukan audit pencatatan unit kurikulum untuk prodi *Animation and Multimedia Design* (180 dari 215 data historis tercatat 0 MK di kedua semester), serta kembangkan iterasi model tahap awal akhir Semester 1 berbasis **`Set 5`** (CV ROC-AUC **0,9302**) agar intervensi dapat dimulai sebelum nilai Semester 2 keluar.