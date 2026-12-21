"""Prototype Streamlit: Sistem Deteksi Dini Risiko Dropout Mahasiswa - Jaya Jaya Institut.

Jalankan secara lokal:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Konfigurasi halaman
st.set_page_config(
    page_title="Early Warning Dropout - Jaya Jaya Institut",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Gaya visual bersih, minimalis, dan konsisten
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-box {
        background: #0F172A;
        color: #F8FAFC;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        color: #F8FAFC;
        font-size: 1.65rem;
        margin: 0 0 0.25rem 0;
        font-weight: 700;
    }
    .hero-box p {
        color: #CBD5E1;
        margin: 0;
        font-size: 0.96rem;
    }
    .risk-card {
        padding: 1.1rem 1.35rem;
        border-radius: 10px;
        border-left: 6px solid #64748B;
        background: #F8FAFC;
        color: #0F172A;
        margin-bottom: 0.85rem;
    }
    .risk-high {
        border-left-color: #C2410C;
        background: #FFF7ED;
    }
    .risk-med {
        border-left-color: #B45309;
        background: #FFFBEB;
    }
    .risk-low {
        border-left-color: #047857;
        background: #ECFDF5;
    }
    .risk-title {
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
        color: #475569;
    }
    .risk-score {
        font-size: 2.1rem;
        font-weight: 700;
        line-height: 1.15;
        margin: 0;
    }
    .risk-sub {
        font-size: 0.92rem;
        color: #334155;
        margin-top: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Konstanta fitur & pemetaan label
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "model" / "dropout_model.joblib",
    BASE_DIR / "dropout_model.joblib",
]

COURSE_MAP = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing Mgmt",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}
COURSE_LABELS = {name: code for code, name in sorted(COURSE_MAP.items(), key=lambda x: x[1])}

CAT_COLS = ["Course"]
NUM_COLS = [
    "Tuition_fees_up_to_date",
    "Debtor",
    "Scholarship_holder",
    "Gender",
    "Age_at_enrollment",
    "Admission_grade",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
]
REQUIRED_FEATURES = CAT_COLS + NUM_COLS

RISK_LOW_LIMIT = 30.0
RISK_HIGH_LIMIT = 50.0


@st.cache_resource(show_spinner=False)
def load_model():
    """Memuat pipeline model dari folder model/ (atau fallback root proyek)."""
    found_path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if found_path is None:
        raise FileNotFoundError(
            "Berkas model 'model/dropout_model.joblib' tidak ditemukan. "
            "Pastikan folder model/ berada sejajar dengan app.py."
        )
    return joblib.load(found_path), found_path


def classify_risk_label(prob_pct: float) -> str:
    if prob_pct >= RISK_HIGH_LIMIT:
        return "Tinggi (>=50%)"
    if prob_pct >= RISK_LOW_LIMIT:
        return "Sedang (30-49%)"
    return "Rendah (<30%)"


def compute_grouped_factors(model, row_df: pd.DataFrame) -> list[tuple[str, float, str]]:
    """Hitung kontribusi linear model yang dikelompokkan agar mudah dibaca staf akademik.

    Menggabungkan pasangan (enrolled + approved) per semester dan rata-rata nilai
    guna menghindari salah tafsir akibat multikolinearitas antar-fitur.
    """
    prep = model.named_steps["prep"]
    clf = model.named_steps["model"]
    scaler = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]

    x_num = scaler.transform(row_df[NUM_COLS])[0]
    x_cat = ohe.transform(row_df[CAT_COLS])[0]
    x_all = np.concatenate([x_num, x_cat])

    coefs = clf.coef_[0]
    contrib = x_all * coefs
    num_c = {col: float(contrib[i]) for i, col in enumerate(NUM_COLS)}
    course_c = float(contrib[len(NUM_COLS) :].sum())

    r = row_df.iloc[0]
    c_code = int(r["Course"])
    c_name = COURSE_MAP.get(c_code, f"Kode {c_code}")

    s1_enr, s1_app = int(r["Curricular_units_1st_sem_enrolled"]), int(r["Curricular_units_1st_sem_approved"])
    s2_enr, s2_app = int(r["Curricular_units_2nd_sem_enrolled"]), int(r["Curricular_units_2nd_sem_approved"])

    grouped = [
        (
            f"Progres Kelulusan Sem 2 ({s2_app}/{s2_enr} MK lulus)",
            num_c["Curricular_units_2nd_sem_enrolled"] + num_c["Curricular_units_2nd_sem_approved"],
            "Performa kelulusan semester 2",
        ),
        (
            f"Progres Kelulusan Sem 1 ({s1_app}/{s1_enr} MK lulus)",
            num_c["Curricular_units_1st_sem_enrolled"] + num_c["Curricular_units_1st_sem_approved"],
            "Performa kelulusan semester 1",
        ),
        (
            f"Rata-rata Nilai Sem 1-2 ({r['Curricular_units_1st_sem_grade']:.1f} & {r['Curricular_units_2nd_sem_grade']:.1f}/20)",
            num_c["Curricular_units_1st_sem_grade"] + num_c["Curricular_units_2nd_sem_grade"],
            "Gabungan rata-rata nilai dua semester",
        ),
        (
            "Status SPP: Menunggak" if int(r["Tuition_fees_up_to_date"]) == 0 else "Status SPP: Lancar",
            num_c["Tuition_fees_up_to_date"],
            "Pembayaran biaya kuliah",
        ),
        (
            "Status Utang: Berutang" if int(r["Debtor"]) == 1 else "Status Utang: Tidak Berutang",
            num_c["Debtor"],
            "Catatan kewajiban finansial",
        ),
        (
            "Beasiswa: Penerima" if int(r["Scholarship_holder"]) == 1 else "Beasiswa: Non-Beasiswa",
            num_c["Scholarship_holder"],
            "Dukungan beasiswa",
        ),
        (
            f"Program Studi: {c_name}",
            course_c,
            "Efek dasar program studi",
        ),
        (
            f"Usia Saat Masuk: {int(r['Age_at_enrollment'])} tahun",
            num_c["Age_at_enrollment"],
            "Faktor usia masuk",
        ),
        (
            "Gender: Laki-laki" if int(r["Gender"]) == 1 else "Gender: Perempuan",
            num_c["Gender"],
            "Faktor demografis",
        ),
        (
            f"Nilai Masuk: {r['Admission_grade']:.1f}/200",
            num_c["Admission_grade"],
            "Skor seleksi masuk",
        ),
    ]
    grouped.sort(key=lambda item: abs(item[1]), reverse=True)
    return grouped


def generate_recommendations(row: pd.Series, prob_pct: float) -> list[str]:
    """Susun saran tindak lanjut praktis bagi pembimbing akademik dan unit kemahasiswaan."""
    recs: list[str] = []
    if int(row["Tuition_fees_up_to_date"]) == 0 or int(row["Debtor"]) == 1:
        recs.append(
            "**Koordinasi Keuangan Cepat:** Hubungi mahasiswa untuk penjadwalan ulang/cicilan SPP dan cek kelayakan keringanan biaya sebelum registrasi semester berikutnya."
        )
    if int(row["Scholarship_holder"]) == 0 and prob_pct >= RISK_HIGH_LIMIT:
        recs.append(
            "**Asesmen Dukungan Finansial:** Pertimbangkan rekomendasi beasiswa bantuan studi atau program kerja paruh waktu kampus bila terkendala ekonomi."
        )
    s2_enr = int(row["Curricular_units_2nd_sem_enrolled"])
    s2_app = int(row["Curricular_units_2nd_sem_approved"])
    s1_enr = int(row["Curricular_units_1st_sem_enrolled"])
    s1_app = int(row["Curricular_units_1st_sem_approved"])
    if (s2_enr > 0 and s2_app < s2_enr * 0.6) or (s1_enr > 0 and s1_app < s1_enr * 0.6):
        recs.append(
            "**Pendampingan Akademik Intensif:** Jadwalkan sesi dengan dosen wali untuk evaluasi mata kuliah tertunda, *peer tutoring*, dan penyesuaian beban SKS semester depan."
        )
    if int(row["Course"]) == 171 and s1_enr == 0 and s2_enr == 0:
        recs.append(
            "**Verifikasi Data Akademik (Animation & Multimedia Design):** Tidak ada mata kuliah tercatat pada kedua semester. Pastikan status kontrak studi langsung di SIAKAD karena data historis prodi ini kerap mencatat 0 unit."
        )
    if int(row["Age_at_enrollment"]) >= 25 and prob_pct >= RISK_LOW_LIMIT:
        recs.append(
            "**Fleksibilitas Jadwal:** Mahasiswa usia dewasa rentan bentrok waktu kerja/keluarga - tawarkan konsultasi jadwal kuliah fleksibel atau dukungan kelas daring bila tersedia."
        )
    if not recs:
        if prob_pct >= RISK_LOW_LIMIT:
            recs.append(
                "**Pemantauan Berkala:** Lakukan *check-in* ringan bersama dosen wali pada pertengahan semester untuk memastikan performa akademik dan pembayaran SPP tetap stabil."
            )
        else:
            recs.append(
                "**Pertahankan Progres:** Risiko tergolong rendah. Lanjutkan pemantauan rutin dan apresiasi capaian studi untuk menjaga konsistensi hingga kelulusan."
            )
    return recs


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Membaca CSV dengan deteksi otomatis delimiter titik koma (;) atau koma (,)."""
    raw_head = uploaded_file.getvalue()[:2048].decode("utf-8-sig", errors="ignore")
    first_line = raw_head.splitlines()[0] if raw_head else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file, sep=sep)


def build_batch_predictions(df_up: pd.DataFrame, model, threshold: float) -> pd.DataFrame:
    """Hasilkan DataFrame prediksi massal lengkap dan terurut berdasarkan risiko tertinggi."""
    X_batch = df_up[REQUIRED_FEATURES].copy()
    probs = model.predict_proba(X_batch)[:, 1]
    data = {
        "Student_ID": df_up["Student_ID"].values
        if "Student_ID" in df_up.columns
        else [f"MHS-{i+1:04d}" for i in range(len(df_up))],
    }
    if "Status" in df_up.columns:
        data["Status_Data"] = df_up["Status"].values
    data.update(
        {
            "Program_Studi": df_up["Course"].map(COURSE_MAP).fillna(df_up["Course"].astype(str)).values,
            "Status_SPP": df_up["Tuition_fees_up_to_date"].map({1: "Lancar", 0: "Menunggak"}).values,
            "Status_Utang": df_up["Debtor"].map({1: "Berutang", 0: "Tidak"}).values,
            "Beasiswa": df_up["Scholarship_holder"].map({1: "Ya", 0: "Tidak"}).values,
            "MK_Lulus_Sem1": df_up["Curricular_units_1st_sem_approved"].values,
            "MK_Lulus_Sem2": df_up["Curricular_units_2nd_sem_approved"].values,
            "Nilai_Sem2": df_up["Curricular_units_2nd_sem_grade"].round(2).values,
            "Probabilitas_Dropout_%": (probs * 100).round(2),
            "Flag_Intervensi": np.where(probs >= threshold, "Ya", "Tidak"),
            "Kategori_Risiko": [classify_risk_label(p * 100) for p in probs],
        }
    )
    return (
        pd.DataFrame(data)
        .sort_values("Probabilitas_Dropout_%", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


# Header utama
st.markdown(
    """
    <div class="hero-box">
        <h1>Sistem Deteksi Dini Risiko Dropout - Jaya Jaya Institut</h1>
        <p>Alat bantu pembimbing akademik dan tim kemahasiswaan untuk memprediksi risiko mahasiswa tidak menyelesaikan studi serta memprioritaskan intervensi tepat sasaran.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Muat model
try:
    model, model_path = load_model()
except Exception as exc:
    st.error(
        f"Gagal memuat model: {exc}\n\n"
        "Pastikan versi paket sesuai `requirements.txt` (`scikit-learn==1.5.2`, `numpy==2.3.4`, `joblib==1.5.2`)."
    )
    st.stop()

# Sidebar
with st.sidebar:
    st.header("Pengaturan Prediksi")
    threshold = st.slider(
        "Ambang Klasifikasi Risiko (Threshold)",
        min_value=0.20,
        max_value=0.70,
        value=0.50,
        step=0.05,
        help="Gunakan 0,50 untuk keseimbangan presisi & cakupan, atau 0,30 untuk skrining dini agar lebih sedikit kasus dropout yang terlewat.",
    )
    if threshold <= 0.35:
        st.caption("Mode aktif: **Skrining Dini** (sensitivitas lebih tinggi, lebih banyak kandidat didampingi).")
    elif threshold <= 0.55:
        st.caption("Mode aktif: **Seimbang** (rekomendasi standar untuk prioritas bimbingan).")
    else:
        st.caption("Mode aktif: **Presisi Tinggi** (fokus ke kasus paling kritis).")

    st.divider()
    st.subheader("Ringkasan Model")
    st.markdown(
        """
        - **Algoritma:** Logistic Regression (terkalibrasi)
        - **Jumlah Fitur:** 13 fitur praktis
        - **5x5 Repeated CV ROC-AUC:** `0,954`
        - **Test ROC-AUC (n=726):** `0,977`
        - **Test F1 (t=0,50):** `0,917`
        """
    )
    st.caption(
        "Catatan data: Pada prodi *Animation & Multimedia Design* (kode 171), 180 dari 215 data historis tercatat 0 MK di kedua semester - hasil prediksi untuk kasus tersebut tetap perlu diverifikasi ke SIAKAD."
    )

tab_single, tab_batch, tab_info = st.tabs(
    ["Prediksi Individu", "Screening Massal (CSV)", "Tentang Model & Panduan"]
)

# ==============================================================================
# TAB 1: PREDIKSI INDIVIDU
# ==============================================================================
with tab_single:
    st.subheader("Profil Mahasiswa")
    st.write(
        "Isi 13 data utama di bawah ini, lalu tekan **Hitung Risiko Dropout** untuk melihat peluang, faktor utama, dan rekomendasi pendampingan."
    )

    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1. Akademik Dasar & Demografi**")
            course_name = st.selectbox(
                "Program Studi",
                options=list(COURSE_LABELS.keys()),
                index=list(COURSE_LABELS.keys()).index("Informatics Engineering"),
            )
            gender_label = st.radio("Jenis Kelamin", ["Perempuan", "Laki-laki"], horizontal=True)
            age = st.number_input("Usia Saat Masuk (tahun)", min_value=17, max_value=70, value=20, step=1)
            admission_grade = st.number_input(
                "Nilai Seleksi Masuk (0-200)", min_value=0.0, max_value=200.0, value=125.0, step=0.5
            )

        with col2:
            st.markdown("**2. Status Finansial**")
            tuition_label = st.radio(
                "Status Pembayaran SPP",
                ["Lancar", "Menunggak"],
                horizontal=True,
                help="Apakah seluruh tagihan biaya kuliah saat ini sudah lunas tepat waktu?",
            )
            debtor_label = st.radio("Status Utang ke Kampus", ["Tidak Berutang", "Berutang"], horizontal=True)
            scholarship_label = st.radio("Penerima Beasiswa", ["Tidak", "Ya"], horizontal=True)

            st.markdown("**3. Performa Semester 1**")
            s1_enr = st.number_input("MK Diambil (Sem 1)", min_value=0, max_value=30, value=6, step=1)
            s1_app = st.number_input("MK Lulus (Sem 1)", min_value=0, max_value=30, value=5, step=1)
            s1_grade = st.number_input(
                "Rata-rata Nilai Sem 1 (0-20)", min_value=0.0, max_value=20.0, value=12.0, step=0.1
            )

        with col3:
            st.markdown("**4. Performa Semester 2**")
            s2_enr = st.number_input("MK Diambil (Sem 2)", min_value=0, max_value=30, value=6, step=1)
            s2_app = st.number_input("MK Lulus (Sem 2)", min_value=0, max_value=30, value=4, step=1)
            s2_grade = st.number_input(
                "Rata-rata Nilai Sem 2 (0-20)", min_value=0.0, max_value=20.0, value=11.5, step=0.1
            )
            st.info(
                "Skala nilai mata kuliah pada dataset ini adalah **0-20** (0 bila tidak ada nilai/tidak lulus evaluasi).",
                icon="ℹ️",
            )

        submitted = st.form_submit_button("Hitung Risiko Dropout", type="primary", use_container_width=True)

    if submitted:
        if s1_app > s1_enr:
            st.warning("Jumlah **MK Lulus Sem 1** lebih besar daripada **MK Diambil Sem 1** - mohon cek kembali data input.")
        if s2_app > s2_enr:
            st.warning("Jumlah **MK Lulus Sem 2** lebih besar daripada **MK Diambil Sem 2** - mohon cek kembali data input.")

        row_dict = {
            "Course": COURSE_LABELS[course_name],
            "Tuition_fees_up_to_date": 1 if tuition_label == "Lancar" else 0,
            "Debtor": 1 if debtor_label == "Berutang" else 0,
            "Scholarship_holder": 1 if scholarship_label == "Ya" else 0,
            "Gender": 1 if gender_label == "Laki-laki" else 0,
            "Age_at_enrollment": int(age),
            "Admission_grade": float(admission_grade),
            "Curricular_units_1st_sem_enrolled": int(s1_enr),
            "Curricular_units_1st_sem_approved": int(s1_app),
            "Curricular_units_1st_sem_grade": float(s1_grade),
            "Curricular_units_2nd_sem_enrolled": int(s2_enr),
            "Curricular_units_2nd_sem_approved": int(s2_app),
            "Curricular_units_2nd_sem_grade": float(s2_grade),
        }
        row_df = pd.DataFrame([row_dict])[REQUIRED_FEATURES]
        prob = float(model.predict_proba(row_df)[0, 1])
        prob_pct = prob * 100.0
        flagged = prob >= threshold
        risk_lbl = classify_risk_label(prob_pct)

        if prob_pct >= RISK_HIGH_LIMIT:
            card_cls, color_hex, verdict = "risk-high", "#C2410C", "Risiko Tinggi - Perlu Intervensi Prioritas"
        elif prob_pct >= RISK_LOW_LIMIT:
            card_cls, color_hex, verdict = "risk-med", "#B45309", "Risiko Sedang - Perlu Pemantauan Aktif"
        else:
            card_cls, color_hex, verdict = "risk-low", "#047857", "Risiko Rendah - Progres Studi Relatif Aman"

        res_l, res_r = st.columns([1.15, 1.0])
        with res_l:
            st.markdown(
                f"""
                <div class="risk-card {card_cls}">
                    <div class="risk-title">{risk_lbl}</div>
                    <p class="risk-score" style="color:{color_hex};">{prob_pct:.1f}%</p>
                    <div class="risk-sub">
                        <strong>{verdict}</strong><br>
                        Status pada threshold <strong>{threshold:.2f}</strong>:
                        {"<strong>Terdeteksi Berisiko Dropout</strong>" if flagged else "Di bawah ambang intervensi utama"}.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob, 0.0), 1.0))

            st.markdown("**Rekomendasi Tindak Lanjut**")
            for rec in generate_recommendations(row_df.iloc[0], prob_pct):
                st.markdown(f"- {rec}")

        with res_r:
            st.markdown("**Faktor Utama yang Memengaruhi Skor**")
            grouped = compute_grouped_factors(model, row_df)[:6]
            chart_df = pd.DataFrame(
                [
                    {
                        "Faktor": label,
                        "Kontribusi (Log-Odds)": round(val, 2),
                        "Arah": "Meningkatkan risiko" if val > 0 else "Menurunkan risiko",
                    }
                    for label, val, _ in grouped
                ]
            )
            st.dataframe(chart_df, hide_index=True, use_container_width=True)
            st.caption(
                "Nilai positif (+) mendorong probabilitas *dropout* naik relatif terhadap profil rata-rata historis; nilai negatif (-) bersifat protektif."
            )

# ==============================================================================
# TAB 2: SCREENING MASSAL (CSV)
# ==============================================================================
with tab_batch:
    st.subheader("Screening Massal Daftar Mahasiswa (CSV)")
    st.write(
        "Unggah berkas CSV (seperti `enrolled_students.csv` atau `data.csv`) untuk memetakan prioritas bimbingan seluruh mahasiswa aktif sekaligus. Delimiter koma (`,`) dan titik koma (`;`) didukung otomatis."
    )

    sample_template = pd.DataFrame(
        [
            {
                "Student_ID": "CONTOH-001",
                "Course": 9119,
                "Tuition_fees_up_to_date": 0,
                "Debtor": 1,
                "Scholarship_holder": 0,
                "Gender": 1,
                "Age_at_enrollment": 22,
                "Admission_grade": 122.0,
                "Curricular_units_1st_sem_enrolled": 6,
                "Curricular_units_1st_sem_approved": 1,
                "Curricular_units_1st_sem_grade": 10.5,
                "Curricular_units_2nd_sem_enrolled": 6,
                "Curricular_units_2nd_sem_approved": 0,
                "Curricular_units_2nd_sem_grade": 0.0,
            }
        ]
    )
    st.download_button(
        "Unduh Contoh Template CSV",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="template_input_mahasiswa.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Pilih file CSV mahasiswa", type=["csv"])
    if uploaded is not None:
        try:
            df_up = read_uploaded_csv(uploaded)
        except Exception as exc:
            st.error(f"Gagal membaca file CSV: {exc}")
            st.stop()

        missing_cols = [c for c in REQUIRED_FEATURES if c not in df_up.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut tidak ditemukan pada file CSV: `{missing_cols}`")
            st.stop()

        if df_up[REQUIRED_FEATURES].isna().any().any():
            na_info = df_up[REQUIRED_FEATURES].isna().sum()
            na_cols = {k: int(v) for k, v in na_info.items() if v > 0}
            st.error(f"Ditemukan nilai kosong pada fitur wajib: {na_cols}. Bersihkan data terlebih dahulu.")
            st.stop()

        out_df = build_batch_predictions(df_up, model, threshold)

        total = len(out_df)
        n_high = int((out_df["Probabilitas_Dropout_%"] >= RISK_HIGH_LIMIT).sum())
        n_crit = int((out_df["Probabilitas_Dropout_%"] >= 70.0).sum())
        n_med = int(
            ((out_df["Probabilitas_Dropout_%"] >= RISK_LOW_LIMIT) & (out_df["Probabilitas_Dropout_%"] < RISK_HIGH_LIMIT)).sum()
        )
        n_low = int((out_df["Probabilitas_Dropout_%"] < RISK_LOW_LIMIT).sum())

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Mahasiswa", f"{total:,}")
        k2.metric("Risiko Tinggi (≥50%)", f"{n_high:,}", f"{n_high/total*100:.1f}%")
        k3.metric("Prioritas Kritis (≥70%)", f"{n_crit:,}", f"{n_crit/total*100:.1f}%")
        k4.metric("Risiko Sedang (30-49%)", f"{n_med:,}", f"{n_med/total*100:.1f}%")
        k5.metric("Risiko Rendah (<30%)", f"{n_low:,}", f"{n_low/total*100:.1f}%")

        f1, f2 = st.columns(2)
        with f1:
            sel_prodi = st.multiselect(
                "Filter Program Studi",
                options=sorted(out_df["Program_Studi"].unique().tolist()),
                default=[],
            )
        with f2:
            sel_risk = st.multiselect(
                "Filter Kategori Risiko",
                options=["Tinggi (>=50%)", "Sedang (30-49%)", "Rendah (<30%)"],
                default=[],
            )

        filtered = out_df.copy()
        if sel_prodi:
            filtered = filtered[filtered["Program_Studi"].isin(sel_prodi)]
        if sel_risk:
            filtered = filtered[filtered["Kategori_Risiko"].isin(sel_risk)]

        if not filtered.empty:
            st.markdown("**Sebaran Risiko Tinggi (≥50%) per Program Studi (Top 10)**")
            hr_by_course = (
                filtered[filtered["Probabilitas_Dropout_%"] >= RISK_HIGH_LIMIT]["Program_Studi"]
                .value_counts()
                .head(10)
            )
            if not hr_by_course.empty:
                st.bar_chart(hr_by_course, color="#C2410C")
            else:
                st.info("Tidak ada mahasiswa pada kategori Risiko Tinggi sesuai filter saat ini.")

        st.markdown(f"**Daftar Hasil Prediksi ({len(filtered):,} baris ditampilkan)**")
        st.dataframe(filtered, hide_index=True, use_container_width=True)

        st.download_button(
            "Unduh Hasil Prediksi (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_dropout.csv",
            mime="text/csv",
            type="primary",
        )

# ==============================================================================
# TAB 3: TENTANG MODEL & PANDUAN
# ==============================================================================
with tab_info:
    st.subheader("Ringkasan Metodologi & Batasan Penggunaan")
    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown(
            """
            **Dataset & Perumusan Masalah**
            - Sumber: *Predict Students' Dropout and Academic Success* (Realinho et al., 2021), 4.424 mahasiswa dan 37 kolom.
            - Target pelatihan biner: `Dropout` (`1`, n=1.421) vs `Graduate` (`0`, n=2.209) - total **3.630 mahasiswa** yang status akhirnya sudah pasti.
            - Sebanyak **794 mahasiswa `Enrolled`** diposisikan sebagai target pemantauan *early warning*.

            **Alasan Pemilihan 13 Fitur Praktis**
            - Menghilangkan 4 kolom kode pendidikan/pekerjaan orang tua yang tidak memiliki pemetaan label lengkap pada dokumentasi sumber serta kolom makroekonomi yang sulit diisi staf akademik per individu.
            - Hasil pengujian membuktikan 13 fitur praktis justru menyamai atau melampaui performa 36 fitur lengkap pada `Logistic Regression` (**CV ROC-AUC 0,9477** vs 0,9453).
            """
        )
    with c_b:
        st.markdown(
            """
            **Performa Model Final (`Logistic Regression`, `C=1.0`, `class_weight=None`)**
            | Metrik | Repeated 5x5 CV | Hold-out Test (n=726) |
            | --- | :---: | :---: |
            | ROC-AUC | 0,9543 ± 0,0072 | 0,9765 |
            | PR-AUC | 0,9531 ± 0,0065 | 0,9748 |
            | F1-Score (t=0,50) | 0,8829 ± 0,0101 | 0,9171 |
            | Recall (t=0,50) | 0,8355 ± 0,0167 | 0,9155 |
            | Precision (t=0,50) | 0,9364 ± 0,0137 | 0,9187 |
            | Accuracy (t=0,50) | 0,9133 ± 0,0071 | 0,9353 |

            **Keterbatasan yang Perlu Diperhatikan**
            - **Alat bantu prioritas, bukan vonis:** Skor risiko bersifat asosiatif historis untuk memprioritaskan bimbingan, bukan bukti sebab-akibat langsung.
            - **Cohort `Enrolled`:** Rata-rata MK lulus cohort aktif lebih rendah karena sebagian masih di tengah masa studi - gunakan ambang ≥70% bila sumber daya konseling terbatas.
            - **Prodi kode 171 (*Animation & Multimedia Design*):** 180 dari 215 data historis tercatat 0 MK pada kedua semester, sehingga prediksi wajib diverifikasi manual.
            """
        )
