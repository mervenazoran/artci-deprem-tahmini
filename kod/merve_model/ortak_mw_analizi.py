"""Danışman ikinci incelemesi (11 Aralık 2026) – Ortak moment büyüklüğü (Mw) ölçeğinde duyarlılık analizi.

Bütün büyüklükler Scordilis (2006) küresel dönüşüm bağıntılarıyla ortak Mw ölçeğine çevrilir:
    mb → Mw = 0,85 mb + 1,03          (3,5 ≤ mb ≤ 6,2)
    Ms → Mw = 0,67 Ms + 2,07          (3,0 ≤ Ms ≤ 6,1)
    Ms → Mw = 0,99 Ms + 0,08          (6,2 ≤ Ms ≤ 8,2)
Moment büyüklüğü türleri (mww, mwc, mwb, mwr, mw, mwp) olduğu gibi bırakılır. Diğer türler (ml, md, mh vb.; artçıların
yaklaşık %1,2'si) için küresel bir bağıntı kullanılmadığından değerleri değiştirilmez.
Artçının büyüklüğü (hedef), ana deprem büyüklüğü ve önceki artçılara ait girdiler (ortalama ve en büyük) dönüştürülmüş
değerlerle yeniden hesaplanır. Ana deprem büyüklük türü ham katalogdan alınır.
Modeller Yaklaşım A girdileri ve ana deneyde seçilen ayarlarla, ana deneyle aynı dizi bazlı 5 katlı bölmede eğitilir
(Tablo 10'daki diğer duyarlılık analizleriyle aynı düzen).

Mevcut sonuç dosyalarına, modellere ve demoya dokunmaz. Çıktılar sonuclar/duyarlilik/ortak_mw_*.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\ortak_mw_analizi.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import duyarlilik_analizi as D
import modelleme as M

import numpy as np
import pandas as pd

C = D.CIKTI
MW = {"mww", "mwc", "mwb", "mwr", "mw", "mwp"}
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def mw_cevir(m, tur):
    m = np.asarray(m, float); tur = pd.Series(tur).str.lower().to_numpy()
    out = m.copy()
    mb = tur == "mb"
    out[mb] = 0.85 * m[mb] + 1.03
    ms = tur == "ms"
    out[ms] = np.where(m[ms] <= 6.1, 0.67 * m[ms] + 2.07, 0.99 * m[ms] + 0.08)
    return out


def main():
    ayar, egitim, _, y_eski, g, katlar = D.yukle()
    kat = pd.read_csv(M.KOK / "veri" / "ham" / "katalog_1980_2026.csv", low_memory=False, usecols=["id", "magType"])
    ana_tur = egitim[["dizi_id"]].merge(kat, left_on="dizi_id", right_on="id", how="left").magType.to_numpy()
    assert not pd.isna(ana_tur).any()

    e = egitim.copy()
    e["artci_buyukluk"] = mw_cevir(e.artci_buyukluk, e.magType)
    e["ana_buyukluk"] = mw_cevir(e.ana_buyukluk, ana_tur)
    # önceki artçılara ait girdiler dönüştürülmüş büyüklüklerle (sıra: dizi içinde zamana göre)
    sira = e.sort_values(["dizi_id", "zaman_farki_saat"], kind="stable")
    gb = sira.groupby("dizi_id").artci_buyukluk
    say = gb.cumcount()
    assert (say.to_numpy() == sira.onceki_sayi.to_numpy()).all()
    e.loc[sira.index, "onceki_ort"] = ((gb.cumsum() - sira.artci_buyukluk) / say.replace(0, np.nan)).to_numpy()
    e.loc[sira.index, "onceki_max"] = gb.transform(lambda s: s.shift().cummax()).to_numpy()
    y = e.artci_buyukluk.to_numpy()

    tur = e.magType.str.lower()
    ozet_tur = dict(n=len(e), mb=int((tur == "mb").sum()), ms=int((tur == "ms").sum()), mw=int(tur.isin(MW).sum()),
                    diger=int((~tur.isin(MW | {"mb", "ms"})).sum()),
                    mb_6_2_ustu=int(((tur == "mb") & (egitim.artci_buyukluk > 6.2)).sum()),
                    dizi=int(e.dizi_id.nunique()),
                    ana_mb_dizi=int(e.loc[pd.Series(ana_tur).str.lower().eq("mb").to_numpy(), "dizi_id"].nunique()),
                    ana_ms_dizi=int(e.loc[pd.Series(ana_tur).str.lower().eq("ms").to_numpy(), "dizi_id"].nunique()),
                    ms_6_1_ustu=int(((tur == "ms") & (egitim.artci_buyukluk > 6.1)).sum()),
                    min_mw=float(y.min()), ort_eski=float(y_eski.mean()), ort_yeni=float(y.mean()),
                    std_eski=float(y_eski.std()), std_yeni=float(y.std()), M6_eski=int((y_eski >= 6).sum()), M6_yeni=int((y >= 6).sum()))
    print(ozet_tur)

    p = D.cv_modeller(e, y, katlar, M.SISMIK, ayar)
    s = D.ozet(p, y, katlar)
    sabit = np.full(len(y), np.nan)
    for tr, te in katlar:
        sabit[te] = np.median(y[tr])
    s_sabit = np.mean([mae(sabit[te], y[te]) for _, te in katlar])
    s["sabit_ortanca_MAE"] = s_sabit
    s["sabite_gore_%"] = (s_sabit - s.MAE) / s_sabit * 100
    print("Katların eğitim ortancaları:", [round(float(np.median(y[tr])), 3) for tr, _ in katlar])
    print(s.round(4).to_string(index=False))
    m6 = y >= 6
    sn = dict(M6_n=int(m6.sum()), M6_sapma_XGB=float(np.mean(p["XGBoost"][m6] - y[m6])), M6_MAE_XGB=mae(p["XGBoost"][m6], y[m6]),
              M6_sapma_eski_tanim=float(np.mean(p["XGBoost"][y_eski >= 6] - y[y_eski >= 6])))
    print(sn)
    s.to_csv(C / "ortak_mw_cv.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame([{**ozet_tur, **sn, "ortancalar": str([float(np.median(y[tr])) for tr, _ in katlar])}]).to_csv(
        C / "ortak_mw_ozet.csv", index=False, encoding="utf-8-sig", float_format="%.4f")


if __name__ == "__main__":
    main()
