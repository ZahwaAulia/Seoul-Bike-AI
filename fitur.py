"""Fungsi untuk menyusun input pengguna menjadi fitur yang sama persis
dengan data training (Bab V: transformation dan feature engineering)."""
import numpy as np
import pandas as pd

JAM_SIBUK = [7, 8, 9, 17, 18, 19]
MUSIM = ["Autumn", "Spring", "Summer", "Winter"]


def musim_dari_tanggal(tanggal):
    """Pembagian musim yang dipakai dataset Seoul: Winter = Des-Feb, Spring = Mar-Mei,
    Summer = Jun-Agu, Autumn = Sep-Nov."""
    bulan = tanggal.month
    if bulan in (12, 1, 2):
        return "Winter"
    if bulan in (3, 4, 5):
        return "Spring"
    if bulan in (6, 7, 8):
        return "Summer"
    return "Autumn"


def titik_embun(suhu, kelembapan):
    """Perkiraan dew point (derajat C) dari suhu dan kelembapan (rumus Magnus)."""
    a, b = 17.62, 243.12
    g = np.log(max(kelembapan, 1) / 100) + a * suhu / (b + suhu)
    return float(b * g / (a - g))


def susun_fitur(tanggal, jam, suhu, kelembapan, angin, jarak_pandang,
                dew_point, radiasi, hujan, salju, libur, kolom):
    """Mengembalikan DataFrame 1 baris dengan kolom berurutan seperti X_train."""
    musim = musim_dari_tanggal(tanggal)
    hari = tanggal.weekday()  # 0 = Senin, 6 = Minggu (sama dengan dt.dayofweek)
    baris = {
        "hour": jam,
        "temperature": suhu,
        "humidity": kelembapan,
        "wind_speed": angin,
        "visibility": jarak_pandang,
        "dew_point": dew_point,
        "solar_radiation": radiasi,
        "rainfall": hujan,
        "snowfall": salju,
        "holiday": int(libur),
        "month": tanggal.month,
        "day_of_week": hari,
        "is_weekend": int(hari >= 5),
        "is_rush_hour": int(jam in JAM_SIBUK),
    }
    for m in MUSIM:
        baris["season_" + m] = int(m == musim)
    return pd.DataFrame([baris])[kolom]
