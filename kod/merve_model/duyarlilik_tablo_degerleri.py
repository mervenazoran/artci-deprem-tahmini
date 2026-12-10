"""Makale Tablo 4 ve Tablo 7 için ek satırların kesin değerleri (danışman düzeltmeleri, 10 Aralık 2026):
Yaklaşım C (olay öncesi, 9 girdi) ve Gutenberg–Richter beklenen değeri için katların MAE/RMSE/R² ortalamaları;
Tablo 7'deki dokuz karşılaştırma için Holm düzeltmesi ve sıra-çift-serisel etki büyüklüğü.
Çıktı: sonuclar/duyarlilik/tablo4_ek_satirlar.csv, tablo7_holm.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duyarlilik_analizi as D
import istatistik_testi as IT
import modelleme as M
import numpy as np
import pandas as pd
from scipy import stats

ayar, egitim, _, y, g, katlar = D.yukle()
p = D.cv_modeller(egitim, y, katlar, D.OLAY_ONCESI, ayar)
gr = np.zeros(len(y))
for tr, te in katlar:
    b = np.log10(np.e) / (y[tr].mean() - 4.45); gr[te] = 4.45 + 1 / (b * np.log(10))
p["G–R beklenen değeri"] = gr
sat = []
for ad, t in p.items():
    o = [M.olc(y[te], t[te]) for _, te in katlar]
    sat.append(dict(model=ad, MAE=np.mean([x["MAE"] for x in o]), MAE_std=np.std([x["MAE"] for x in o], ddof=1),
                    RMSE=np.mean([x["RMSE"] for x in o]), R2=np.mean([x["R2"] for x in o])))
s = pd.DataFrame(sat); s["iyilesme"] = (0.30362 - s.MAE) / 0.30362 * 100
print(s.round(4).to_string(index=False))
s.to_csv(D.CIKTI / "tablo4_ek_satirlar.csv", index=False, encoding="utf-8-sig", float_format="%.5f")

o = D.oof_oku()
h = lambda t: np.abs(np.asarray(t) - y)
H = {c: h(o[c]) for c in o.columns if "|" in c}
H["C|XGBoost"] = h(p["XGBoost"]); H["GR"] = h(gr)
kars = [(f"{a}: B − A", f"B|{a}", f"A|{a}") for a in D.UCLU + ["Hibrit"]] + [
    ("XGBoost (B) − basit yöntem", "B|XGBoost", "A|Önceki artçı ortalaması"),
    ("Hibrit (B) − XGBoost (B)", "B|Hibrit", "B|XGBoost"),
    ("XGBoost (B) − G–R beklenen değeri", "B|XGBoost", "GR"),
    ("XGBoost (C) − basit yöntem", "C|XGBoost", "A|Önceki artçı ortalaması"),
    ("XGBoost (C) − XGBoost (A)", "C|XGBoost", "A|XGBoost")]
kod, idx = np.unique(g, return_inverse=True); n = np.bincount(idx)
rng = np.random.default_rng(M.TOHUM)
r = []
for ad, a, b in kars:
    dd = np.bincount(idx, weights=H[a]) / n - np.bincount(idx, weights=H[b]) / n
    d = dd[dd != 0]; rk = stats.rankdata(np.abs(d))
    r.append(dict(karsilastirma=ad, **IT.kat_testi(H[a], H[b], katlar), **IT.dizi_testi(H[a], H[b], g, rng),
                  goreli_yuzde=(H[a].mean() - H[b].mean()) / H[b].mean() * 100,
                  r_rb=(rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()))
r = pd.DataFrame(r)
r["p_t_holm"] = D.holm(r.p_ttest_duzeltilmis); r["p_w_holm"] = D.holm(r.p_wilcoxon_dizi)
pd.set_option("display.width", 300)
print(r[["karsilastirma", "kat_fark_ort", "kat_GA_alt", "kat_GA_ust", "p_ttest_duzeltilmis", "p_t_holm", "kat_iyi_sayisi",
         "boot_GA_alt", "boot_GA_ust", "p_wilcoxon_dizi", "p_w_holm", "goreli_yuzde", "r_rb"]].to_string(index=False, float_format=lambda v: f"{v:.5g}"))
r.to_csv(D.CIKTI / "tablo7_holm.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
