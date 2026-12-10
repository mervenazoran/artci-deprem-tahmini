"""Ek: XGBoost'un Gutenberg–Richter beklenen değerine karşı istatistiksel testi (danışman maddesi 11).
G–R beklenen değeri: her katta eğitim kısmından Aki–Utsu b-değeri, tahmin = Mc − ΔM/2 + 1/(b ln10), Mc = 4,5.
Çıktı: sonuclar/duyarlilik/gr_testleri.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duyarlilik_analizi as D
import istatistik_testi as IT
import modelleme as M
import numpy as np
import pandas as pd

ayar, egitim, turkiye, y, g, katlar = D.yukle()
o = D.oof_oku()
gr = np.zeros(len(y))
for tr, te in katlar:
    b = np.log10(np.e) / (y[tr].mean() - 4.45)
    gr[te] = 4.45 + 1 / (b * np.log(10))
X = egitim[D.OLAY_ONCESI]
oo = np.zeros(len(y))
for k, (tr, te) in enumerate(katlar, 1):
    oo[te] = M.model_kur("XGBoost", "A (sismik)", ayar, k).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
rng = np.random.default_rng(M.TOHUM)
h = lambda p: np.abs(p - y)
s = []
for ad, p in [("XGBoost (B) − G–R", o["B|XGBoost"].to_numpy()), ("Olay öncesi XGBoost − G–R", oo),
              ("Basit yöntem − G–R", o["A|Önceki artçı ortalaması"].to_numpy())]:
    s.append(dict(karsilastirma=ad, MAE_1=h(p).mean(), MAE_GR=h(gr).mean(),
                  iyilesme_yuzde=(h(gr).mean() - h(p).mean()) / h(gr).mean() * 100,
                  **IT.kat_testi(h(p), h(gr), katlar), **IT.dizi_testi(h(p), h(gr), g, rng)))
s = pd.DataFrame(s)
pd.set_option("display.width", 250)
print(s.round(5).to_string(index=False))
# Türkiye: G–R bütün eğitimden
b = np.log10(np.e) / (y.mean() - 4.45); grt = 4.45 + 1 / (b * np.log(10))
for v, d in turkiye.groupby("turkiye_vakasi"):
    print(v, "G–R MAE", round(np.mean(np.abs(grt - d.artci_buyukluk)), 3))
print("Hepsi G–R MAE", round(np.mean(np.abs(grt - turkiye.artci_buyukluk)), 3), "b", round(b, 3), "tahmin", round(grt, 3))
s.to_csv(D.CIKTI / "gr_testleri.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
