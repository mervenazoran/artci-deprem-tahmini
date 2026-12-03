"""Hata analizi – XGBoost (Yaklaşım B) hatası artçı büyüklüğüne göre nasıl değişiyor? (makale, Bulgular/Tartışma)

Aynı 5 katlı dizi bazlı bölme ve her katın Optuna ayarlarıyla görülmemiş veri tahminleri üretilir.
Hata = tahmin − gerçek (negatif: düşük tahmin). Büyüklük sınıflarına göre ve her dizinin en büyük artçısı için
ortalama sapma ve MAE hesaplanır.

Bu betik demoya dokunmaz.
Çıktı : sonuclar/makale/hata_buyukluk_sinifi.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\hata_analizi.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

CIKTI = M.KOK / "sonuclar" / "makale"
YAK = "B (sismik + dış faktör)"


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    e = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    X, y, g = e[M.YAKLASIMLAR[YAK]], e[M.HEDEF].to_numpy(), e["dizi_id"].to_numpy()
    p = np.zeros(len(y))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=M.KAT).split(X, y, g), 1):
        p[te] = M.model_kur("XGBoost", YAK, ayar, k).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    e["tahmin"], e["hata"] = p, p - y
    e["sinif"] = pd.cut(y, [4.4, 4.99, 5.49, 5.99, 10], labels=["4,5–5,0", "5,0–5,5", "5,5–6,0", "≥ 6,0"])

    satir = []
    for ad, t in list(e.groupby("sinif", observed=True)) + [("Her dizinin en büyük artçısı",
                                                            e.loc[e.groupby("dizi_id")[M.HEDEF].idxmax()]),
                                                           ("Hepsi", e)]:
        satir.append(dict(grup=ad, n=len(t), ortalama_sapma=t.hata.mean(), MAE=t.hata.abs().mean(),
                          ortalama_tahmin=t.tahmin.mean(), dusuk_tahmin_orani=(t.hata < 0).mean()))
    s = pd.DataFrame(satir)
    CIKTI.mkdir(parents=True, exist_ok=True)
    s.round(4).to_csv(CIKTI / "hata_buyukluk_sinifi.csv", index=False, encoding="utf-8-sig")
    print(s.round(3).to_string(index=False))
    print(f"\nTahminlerin std: {p.std():.3f} · gerçek değerlerin std: {y.std():.3f} · aralık {p.min():.2f}–{p.max():.2f}")


if __name__ == "__main__":
    main()
