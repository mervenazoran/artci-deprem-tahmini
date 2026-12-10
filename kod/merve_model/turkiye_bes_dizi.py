"""Danışman maddesi 7 – Türkiye'deki M≥7 bütün diziler: Kahramanmaraş 2023, İzmit 1999, Düzce 1999, Van 2011,
Sisam–İzmir 2020.

İlk üç dizi proje tasarımında test için ayrılmıştı. Düzce 1999 ve Van 2011 eğitim verisindeydi; burada
beş dizi de eğitimden çıkarılarak modeller (Optuna "son" ayarlarıyla) yeniden eğitilir ve beşinde test edilir.
Mevcut sonuçlara, modellere ve demoya dokunmaz. Çıktı: sonuclar/duyarlilik/turkiye_bes_dizi*.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\turkiye_bes_dizi.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M
import quantile_model as Q
import duyarlilik_analizi as D

import numpy as np
import pandas as pd

EK = {"usp0009hev": "Duzce_1999", "usp000j9rr": "Van_2011"}
SIRA = ["Kahramanmaras_2023", "Izmit_1999", "Duzce_1999", "Van_2011", "Sisam_Izmir_2020", "Hepsi"]


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    df["vaka"] = df["turkiye_vakasi"].fillna(df["dizi_id"].map(EK))
    test = df[df.vaka.notna()].copy()
    egitim = df[df.vaka.isna()].reset_index(drop=True)
    y = egitim[M.HEDEF].to_numpy(); yt = test[M.HEDEF].to_numpy()
    print(f"Eğitim: {len(egitim)} artçı, {egitim.dizi_id.nunique()} dizi | Test: {test.vaka.value_counts().to_dict()}")
    b = np.log10(np.e) / (y.mean() - 4.45); gr = 4.45 + 1 / (b * np.log(10))

    satir, artci = [], []
    for etiket, yak, girdiler in [("A", "A (sismik)", M.SISMIK), ("B", "B (sismik + dış faktör)", M.SISMIK + M.DIS),
                                  ("Olay öncesi", "A (sismik)", D.OLAY_ONCESI)]:
        p = {}
        for ad, kur in M.modeller().items():
            m = (M.model_kur(ad, yak, ayar) if ad in D.UCLU else kur()).fit(egitim[girdiler], y)
            p[ad] = m.predict(test[girdiler])
        p["Hibrit"] = np.mean([p[a] for a in D.UCLU], axis=0)
        p["G–R beklenen değeri"] = np.full(len(yt), gr)
        qa, qo, qu, _ = Q.quantile_tahmin(Q.lgbm_ayar(ayar, yak), egitim[girdiler], y, test[girdiler])
        for v in SIRA:
            mk = np.ones(len(yt), bool) if v == "Hepsi" else (test.vaka == v).to_numpy()
            r = dict(girdiler=etiket, deprem=v, n=int(mk.sum()))
            for ad, t in p.items():
                r[ad] = float(np.mean(np.abs(t[mk] - yt[mk])))
            r["PICP"] = float(np.mean((yt[mk] >= qa[mk]) & (yt[mk] <= qu[mk])))
            r["MPIW"] = float(np.mean(qu[mk] - qa[mk]))
            r["en_buyuk_artci"] = float(yt[mk].max())
            satir.append(r)
        artci.append(test.assign(girdiler=etiket, XGBoost=p["XGBoost"], alt=qa, orta=qo, ust=qu)[
            ["girdiler", "vaka", "artci_zaman", "zaman_farki_saat", M.HEDEF, "XGBoost", "alt", "orta", "ust"]])

    s = pd.DataFrame(satir)
    s["XGB_iyilesme_%"] = (s["Önceki artçı ortalaması"] - s["XGBoost"]) / s["Önceki artçı ortalaması"] * 100
    pd.set_option("display.width", 250)
    for e in ["A", "B", "Olay öncesi"]:
        print(f"\n--- {e} (MAE) ---")
        print(s[s.girdiler == e].drop(columns="girdiler").round(3).to_string(index=False))
    a = pd.concat(artci)
    print("\n--- Aralık dışında kalanlar (B) ---")
    b_ = a[(a.girdiler == "B") & ((a[M.HEDEF] < a.alt) | (a[M.HEDEF] > a.ust))]
    print(b_.round(2).to_string(index=False))
    D.CIKTI.mkdir(parents=True, exist_ok=True)
    s.to_csv(D.CIKTI / "turkiye_bes_dizi.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    a.to_csv(D.CIKTI / "turkiye_bes_dizi_artcilar.csv", index=False, encoding="utf-8-sig", float_format="%.3f")


if __name__ == "__main__":
    main()
