import json
import os
from datetime import date

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fitur import musim_dari_tanggal, susun_fitur, titik_embun


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Seoul Bike AI • Live Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FILE_MODEL = os.path.join(BASE_DIR, "model_terbaik.joblib")
FILE_KOLOM = os.path.join(BASE_DIR, "kolom_fitur.json")
FILE_DATA = os.path.join(BASE_DIR, "seoul_bike_siap_model.csv")


# =========================================================
# 2. FUNGSI HTML
# =========================================================

def tampilkan_html(konten):
    """Menampilkan HTML sebagai elemen halaman, bukan blok kode."""
    html_bersih = "\n".join(
        baris.strip() for baris in konten.splitlines() if baris.strip()
    )
    st.markdown(html_bersih, unsafe_allow_html=True)


def format_angka(nilai):
    """Format angka dengan pemisah ribuan titik."""
    return f"{nilai:,.0f}".replace(",", ".")


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #F2F7F4;
}

.stApp {
    background-color: #070B09;
    background-image:
        radial-gradient(circle at 12% 15%, rgba(16,185,129,.16) 0%, transparent 38%),
        radial-gradient(circle at 88% 80%, rgba(249,115,22,.14) 0%, transparent 42%),
        radial-gradient(circle at 50% 50%, rgba(6,78,59,.12) 0%, transparent 60%);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1360px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* NAVBAR */

.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    background: rgba(255,255,255,.04);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,.08);
    padding: 16px 26px;
    border-radius: 20px;
    margin-bottom: 22px;
}

.brand-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 24px;
    font-weight: 700;
    background: linear-gradient(90deg,#34D399,#A7F3D0,#FB923C);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16,185,129,.15);
    border: 1px solid rgba(52,211,153,.35);
    color: #34D399;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    background: #10B981;
    border-radius: 50%;
    box-shadow: 0 0 10px #10B981;
    animation: pulse 1.5s infinite;
}

@keyframes pulse {
    0% { transform: scale(.95); opacity: .7; }
    50% { transform: scale(1.25); opacity: 1; }
    100% { transform: scale(.95); opacity: .7; }
}

/* PANEL */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17,24,21,.65);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,.09) !important;
    border-radius: 24px;
    padding: 12px;
    box-shadow: 0 20px 40px rgba(0,0,0,.30);
}

/* SPOTLIGHT */

.spotlight-card {
    background: linear-gradient(
        135deg,
        rgba(16,185,129,.22),
        rgba(6,78,59,.45) 55%,
        rgba(249,115,22,.18)
    );
    border: 1px solid rgba(52,211,153,.35);
    border-radius: 22px;
    padding: 28px;
    overflow: hidden;
    box-shadow: 0 15px 35px rgba(16,185,129,.15);
    margin-bottom: 18px;
}

.spotlight-tag {
    display: inline-block;
    background: rgba(0,0,0,.35);
    color: #A7F3D0;
    font-size: 11px;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
}

.spotlight-number {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 56px;
    font-weight: 700;
    line-height: 1.15;
    color: #FFFFFF;
    margin: 6px 0 10px;
}

.spotlight-unit {
    font-size: 20px;
    font-weight: 600;
    color: #6EE7B7;
}

.spotlight-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
}

.meta-chip {
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.12);
    padding: 6px 12px;
    border-radius: 10px;
    font-size: 12px;
    font-weight: 600;
    color: #E2E8F0;
}

/* MINI CARDS */

.mini-card {
    background: rgba(255,255,255,.04);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 16px;
    padding: 16px 18px;
    transition: all .25s ease;
    min-height: 85px;
}

.mini-card:hover {
    background: rgba(255,255,255,.07);
    border-color: rgba(52,211,153,.4);
    transform: translateY(-2px);
}

.mini-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: .8px;
    color: #94A3B8;
    font-weight: 700;
}

.mini-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 22px;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 4px;
}

/* SECTION */

.sec-head {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: #F8FAFC;
}

.sec-sub {
    font-size: 12px;
    color: #94A3B8;
    margin-bottom: 14px;
}

/* WIDGET */

label, .stMarkdown p {
    color: #CBD5E1 !important;
}

div[data-baseweb="slider"] > div > div > div {
    background: linear-gradient(90deg,#10B981,#FB923C) !important;
}

/* DEW POINT */

.dew-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    background: rgba(16,185,129,.10);
    border: 1px solid rgba(52,211,153,.22);
    border-radius: 14px;
    padding: 14px 16px;
    margin-top: 12px;
}

/* RESPONSIVE */

@media (max-width: 768px) {
    .top-bar {
        flex-direction: column;
        align-items: flex-start;
        gap: 14px;
    }

    .spotlight-number {
        font-size: 38px;
    }

    .spotlight-unit {
        font-size: 15px;
    }

    .spotlight-card {
        padding: 20px;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. MEMUAT MODEL
# =========================================================

@st.cache_resource
def muat_model():

    if not os.path.exists(FILE_KOLOM):
        raise FileNotFoundError(
            f"File kolom_fitur.json tidak ditemukan: {FILE_KOLOM}"
        )

    with open(FILE_KOLOM, "r", encoding="utf-8") as file:
        kolom = json.load(file)

    # Coba menggunakan model yang sudah dilatih
    try:
        if not os.path.exists(FILE_MODEL):
            raise FileNotFoundError(FILE_MODEL)

        model_loaded = joblib.load(FILE_MODEL)

        return model_loaded, kolom, "Pre-trained Model"

    except Exception:
        # Jika model tidak tersedia, gunakan Random Forest cadangan
        if not os.path.exists(FILE_DATA):
            raise FileNotFoundError(
                "Model dan dataset cadangan tidak ditemukan."
            )

        from sklearn.ensemble import RandomForestRegressor

        df = pd.read_csv(FILE_DATA)

        kolom_tidak_ada = [
            nama for nama in kolom if nama not in df.columns
        ]

        if kolom_tidak_ada:
            raise ValueError(
                f"Kolom berikut tidak ditemukan di dataset: {kolom_tidak_ada}"
            )

        if "rented_bike_count" not in df.columns:
            raise ValueError(
                "Kolom rented_bike_count tidak ditemukan di dataset."
            )

        X = df[kolom]
        y = df["rented_bike_count"]

        model_baru = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

        model_baru.fit(X, y)

        return model_baru, kolom, "Auto-Trained RF"


try:
    model, kolom, asal_model = muat_model()

except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()


# =========================================================
# 5. TOP NAVIGATION BAR
# =========================================================

tampilkan_html(f"""
<div class="top-bar">
    <div>
        <div class="brand-title">⚡ SEOUL BIKE AI • PULSE</div>

        <div style="font-size:12px;color:#94A3B8;margin-top:2px;">
            Real-Time Urban Mobility & Demand Simulator • Seoul, South Korea
        </div>
    </div>

    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
        <div class="meta-chip" style="margin:0;">
            🧠 {asal_model}
        </div>

        <div class="live-pill">
            <span class="pulse-dot"></span>
            LIVE SIMULATION
        </div>
    </div>
</div>
""")


# =========================================================
# 6. LAYOUT UTAMA
# =========================================================

col_ctrl, col_view = st.columns(
    [1, 1.25],
    gap="large"
)


# =========================================================
# 7. PANEL KONTROL KIRI
# =========================================================

with col_ctrl:

    # -----------------------------------------------------
    # PANEL WAKTU
    # -----------------------------------------------------

    with st.container(border=True):

        tampilkan_html("""
        <div class="sec-head">
            ⏱️ Kontrol Waktu & Skenario
        </div>

        <div class="sec-sub">
            Geser parameter untuk melihat perubahan prediksi secara instan
        </div>
        """)

        w1, w2 = st.columns([1, 1.2])

        with w1:
            tanggal = st.date_input(
                "Tanggal",
                value=date(2018, 6, 19),
                format="DD/MM/YYYY",
                key="tanggal_prediksi"
            )

        with w2:
            jam = st.slider(
                "Jam Operasional",
                min_value=0,
                max_value=23,
                value=18,
                format="%d:00"
            )

        musim = musim_dari_tanggal(tanggal)

        ikon_musim = {
            "Spring": "🌸",
            "Summer": "☀️",
            "Autumn": "🍂",
            "Winter": "❄️"
        }.get(musim, "🌿")

        w3, w4 = st.columns([1.2, 1])

        with w3:
            libur = st.toggle(
                "Hari Libur Nasional (Holiday)",
                value=False
            )

        with w4:
            tampilkan_html(f"""
            <div style="
                text-align:right;
                font-weight:700;
                color:#34D399;
                font-size:14px;
                padding-top:8px;
            ">
                {ikon_musim} {musim}
            </div>
            """)

    # -----------------------------------------------------
    # PANEL CUACA
    # -----------------------------------------------------

    with st.container(border=True):

        tampilkan_html("""
        <div class="sec-head">
            🌦️ Atmosfer & Cuaca
        </div>

        <div class="sec-sub">
            Simulasikan kondisi cuaca di jalanan kota Seoul
        </div>
        """)

        c1, c2 = st.columns(2)

        with c1:
            suhu = st.slider(
                "🌡️ Suhu (°C)",
                -20.0, 40.0, 24.0, 0.5
            )

            angin = st.slider(
                "💨 Angin (m/s)",
                0.0, 8.0, 1.5, 0.1
            )

            radiasi = st.slider(
                "☀️ Radiasi (MJ/m²)",
                0.0, 3.6, 0.5, 0.1
            )

            salju = st.slider(
                "❄️ Salju (cm)",
                0.0, 9.0, 0.0, 0.5
            )

        with c2:
            kelembapan = st.slider(
                "💧 Kelembapan (%)",
                0, 100, 55
            )

            jarak_pandang = st.slider(
                "👁️ Visibilitas (10m)",
                0, 2000, 1800, 50
            )

            hujan = st.slider(
                "🌧️ Hujan (mm)",
                0.0, 35.0, 0.0, 0.5
            )

        dew_point = titik_embun(suhu, kelembapan)

        tampilkan_html(f"""
        <div class="dew-bar">
            <span style="
                font-size:13px;
                font-weight:600;
                color:#CBD5E1;
            ">
                💧 Titik Embun (Dew Point) Otomatis
            </span>

            <span style="
                font-family:'Space Grotesk',sans-serif;
                font-size:18px;
                font-weight:700;
                color:#34D399;
            ">
                {dew_point:.1f} °C
            </span>
        </div>
        """)


# =========================================================
# 8. KALKULASI PREDIKSI 24 JAM
# =========================================================

def fitur_untuk(jam_x):

    return susun_fitur(
        tanggal,
        jam_x,
        suhu,
        kelembapan,
        angin,
        jarak_pandang,
        dew_point,
        radiasi,
        hujan,
        salju,
        libur,
        kolom
    )


semua_jam_df = pd.concat(
    [fitur_untuk(j) for j in range(24)],
    ignore_index=True
)

prediksi_mentah = model.predict(semua_jam_df)

prediksi_list = [
    max(0.0, float(nilai))
    for nilai in prediksi_mentah
]

hasil_sekarang = prediksi_list[jam]

jam_puncak = int(pd.Series(prediksi_list).idxmax())

nilai_puncak = max(prediksi_list)

rata_harian = sum(prediksi_list) / 24.0


# =========================================================
# 9. STATUS KERAMAIAN
# =========================================================

if hasil_sekarang >= 1500:
    status_demand = "🔥 SURGE DEMAND (Sangat Ramai)"

elif hasil_sekarang >= 700:
    status_demand = "⚡ HIGH ACTIVITY (Ramai)"

elif hasil_sekarang >= 250:
    status_demand = "🚴 MODERATE (Normal)"

else:
    status_demand = "🌙 LOW DEMAND (Sepi)"


# =========================================================
# 10. PANEL HASIL PREDIKSI KANAN
# =========================================================

with col_view:

    with st.container(border=True):

        # -------------------------------------------------
        # SPOTLIGHT CARD
        # -------------------------------------------------

        tampilkan_html(f"""
        <div class="spotlight-card">

            <div style="
                display:flex;
                justify-content:space-between;
                align-items:center;
                flex-wrap:wrap;
                gap:10px;
            ">

                <span class="spotlight-tag">
                    PREDIKSI PUKUL {jam:02d}:00
                </span>

                <span style="
                    font-size:12px;
                    font-weight:700;
                    color:#FDBA74;
                ">
                    {status_demand}
                </span>

            </div>

            <div class="spotlight-number">
                {format_angka(hasil_sekarang)}
                <span class="spotlight-unit">
                    unit sepeda
                </span>
            </div>

            <div class="spotlight-meta">

                <div class="meta-chip">
                    📅 {tanggal.strftime('%d %b %Y')}
                </div>

                <div class="meta-chip">
                    {ikon_musim} {musim}
                </div>

                <div class="meta-chip">
                    🌡️ {suhu:.1f}°C
                </div>

                <div class="meta-chip">
                    💧 {kelembapan}%
                </div>

                <div class="meta-chip">
                    {"🎉 Libur" if libur else "💼 Hari Kerja"}
                </div>

            </div>

        </div>
        """)

        # -------------------------------------------------
        # MINI METRICS
        # -------------------------------------------------

        m1, m2, m3 = st.columns(3)

        with m1:
            tampilkan_html(f"""
            <div class="mini-card">
                <div class="mini-label">
                    🚀 Jam Puncak
                </div>

                <div class="mini-val" style="color:#FB923C;">
                    {jam_puncak:02d}:00
                </div>
            </div>
            """)

        with m2:
            tampilkan_html(f"""
            <div class="mini-card">
                <div class="mini-label">
                    🏆 Max Unit/Jam
                </div>

                <div class="mini-val" style="color:#34D399;">
                    {format_angka(nilai_puncak)}
                </div>
            </div>
            """)

        with m3:
            tampilkan_html(f"""
            <div class="mini-card">
                <div class="mini-label">
                    📊 Rata-rata 24J
                </div>

                <div class="mini-val">
                    {format_angka(rata_harian)}
                </div>
            </div>
            """)

        st.markdown(
            "<div style='height:16px;'></div>",
            unsafe_allow_html=True
        )

        # -------------------------------------------------
        # GRAFIK PREDIKSI
        # -------------------------------------------------

        jam_labels = [
            f"{j:02d}:00"
            for j in range(24)
        ]

        fig = go.Figure()

        # Garis prediksi sepanjang 24 jam
        fig.add_trace(go.Scatter(
            x=jam_labels,
            y=prediksi_list,
            mode="lines",
            name="Estimasi Sepeda",
            line=dict(
                color="#10B981",
                width=3.5,
                shape="spline"
            ),
            fill="tozeroy",
            fillcolor="rgba(16,185,129,.16)",
            hovertemplate=(
                "<b>Pukul %{x}</b><br>"
                "Estimasi: <b>%{y:,.0f} sepeda</b>"
                "<extra></extra>"
            )
        ))

        # Titik jam yang sedang dipilih
        fig.add_trace(go.Scatter(
            x=[f"{jam:02d}:00"],
            y=[hasil_sekarang],
            mode="markers+text",
            name="Jam Dipilih",
            marker=dict(
                size=14,
                color="#FB923C",
                line=dict(
                    width=3,
                    color="#FFFFFF"
                )
            ),
            text=[
                format_angka(hasil_sekarang)
            ],
            textposition="top center",
            textfont=dict(
                color="#FDBA74",
                size=12,
                family="Space Grotesk"
            ),
            hoverinfo="skip"
        ))

        fig.update_layout(
            title=dict(
                text="📈 Kurva Permintaan 24 Jam (Real-Time)",
                font=dict(
                    size=15,
                    color="#F8FAFC",
                    family="Space Grotesk"
                ),
                x=0
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=295,
            margin=dict(
                l=10,
                r=10,
                t=42,
                b=10
            ),
            showlegend=False,
            xaxis=dict(
                showgrid=False,
                color="#94A3B8",
                tickfont=dict(size=11),
                nticks=12
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="rgba(255,255,255,.06)",
                color="#94A3B8",
                tickfont=dict(size=11)
            ),
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "displayModeBar": False
            }
        )