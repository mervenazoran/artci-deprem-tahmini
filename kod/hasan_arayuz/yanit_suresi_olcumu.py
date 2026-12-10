"""Başarı kriteri 5 – yanıt süresi: 10 deprem için tahmin süresi (hedef: 3 saniyeden kısa).

Arayüzün Tahmin sekmesindeki adımların aynısı her deprem için yapılır:
  dış faktörler (Ay evresi formülü, PyEphem ile Ay uzaklığı ve gelgit, kayıtlı ERA5 hava verisi)
  → 17 girdilik satır → A ve B modelleriyle tahmin.
10 deprem: arayüzdeki 5 Türkiye vakası + rastgele seçilen 5 deprem dizisi (tohum 42). Tahmin anı, arayüzdeki
"İlk 1 saat" seçeneği gibi ana depremden 30 dakika sonra; uzaklık 5 km.
Model ve veri yükleme, arayüzde bir kez yapılıp önbellekte tutulduğu için ayrı ölçülür.
10 depremlik tur 5 kez tekrarlanır; ilk tur (ısınma dahil) ve en yavaş tur raporlanır.

Çıktı : sonuclar/tablolar/yanit_suresi.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\hasan_arayuz\\yanit_suresi_olcumu.py
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "kod" / "sude_veri"))
from dis_faktorler import ay_evresi, gelgit  # arayüzle aynı fonksiyonlar

VERI = KOK / "veri" / "islenmis" / "artcilar_dis_faktorlu.csv"
HAVA = KOK / "veri" / "ham" / "hava"
CIKTI = KOK / "sonuclar" / "tablolar" / "yanit_suresi.csv"
SAAT, KM, TUR = 0.5, 5.0, 5


def tek_deprem(seq, modeller):
    """Bir deprem için arayüzdeki tahmin adımları."""
    ilk = seq.sort_values("zaman_farki_saat").iloc[0]
    ana_zaman = ilk.artci_zaman - pd.Timedelta(hours=float(ilk.zaman_farki_saat))
    an = ana_zaman + pd.Timedelta(hours=SAAT)
    ay = float(ay_evresi(pd.Series([an])).iloc[0])
    ay_km, gel = gelgit(an, ilk.ana_enlem, ilk.ana_boylam)
    h = pd.read_csv(HAVA / f"{ilk.dizi_id}.csv", parse_dates=["saat"])
    r = h.iloc[(h.saat - an.floor("h")).abs().argmin()]
    once = seq[seq.zaman_farki_saat < SAAT]
    n = len(once)
    girdi = dict(ana_buyukluk=ilk.ana_buyukluk, ana_derinlik=ilk.ana_derinlik, ana_enlem=ilk.ana_enlem,
                 ana_boylam=ilk.ana_boylam, artci_derinlik=ilk.ana_derinlik, zaman_farki_saat=SAAT, uzaklik_km=KM,
                 onceki_sayi=n, onceki_ort=once.artci_buyukluk.mean() if n else np.nan,
                 onceki_max=once.artci_buyukluk.max() if n else np.nan,
                 onceki_artcidan_saat=SAAT - once.zaman_farki_saat.max() if n else np.nan,
                 ay_evresi=ay, ay_uzaklik_km=ay_km, gelgit_ugal=gel,
                 sicaklik=float(r.sicaklik), basinc=float(r.basinc), yagis=float(r.yagis))
    X = pd.DataFrame([girdi])
    return [float(p["model"].predict(X[p["girdiler"]])[0]) for p in modeller.values()]


def main():
    t0 = time.perf_counter()
    modeller = {h: joblib.load(KOK / "modeller" / f"en_iyi_model_{h}.joblib") for h in "AB"}
    t_model = time.perf_counter() - t0

    t0 = time.perf_counter()
    df = pd.read_csv(VERI, low_memory=False)
    df["artci_zaman"] = pd.to_datetime(df["artci_zaman"], utc=True, format="ISO8601")
    t_veri = time.perf_counter() - t0

    vaka = df.turkiye_vakasi.fillna(df.dizi_id.map({"usp0009hev": "Duzce_1999", "usp000j9rr": "Van_2011"}))
    turkiye = list(df.loc[vaka.notna(), "dizi_id"].unique())                  # arayüzdeki beş Türkiye depremi
    diger = pd.Series(df.loc[vaka.isna(), "dizi_id"].unique()).sample(10 - len(turkiye), random_state=42).tolist()
    diziler = [df[df.dizi_id == d] for d in turkiye + diger]

    turlar = []
    for _ in range(TUR):
        t0 = time.perf_counter()
        for seq in diziler:
            tek_deprem(seq, modeller)
        turlar.append(time.perf_counter() - t0)

    sonuc = pd.DataFrame([
        dict(olcum="Model yükleme (bir kez, önbelleğe alınır)", saniye=t_model),
        dict(olcum="Veri yükleme (bir kez, önbelleğe alınır)", saniye=t_veri),
        dict(olcum="10 deprem – ilk tur", saniye=turlar[0]),
        dict(olcum="10 deprem – en yavaş tur", saniye=max(turlar)),
        dict(olcum="10 deprem – ortalama", saniye=float(np.mean(turlar))),
        dict(olcum="1 deprem – ortalama", saniye=float(np.mean(turlar)) / len(diziler)),
    ]).round(3)
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    sonuc.to_csv(CIKTI, index=False, encoding="utf-8-sig")
    print(sonuc.to_string(index=False))
    print(f"\nHedef: 10 deprem < 3 sn → {'SAĞLANDI' if max(turlar) < 3 else 'SAĞLANMADI'}")
    print("Kaydedildi:", CIKTI)


if __name__ == "__main__":
    main()
