"""Hibrit model – Random Forest, XGBoost ve LightGBM tahminlerinin ortalaması (danışman isteği).

Karşılaştırma modelleme.py ile tamamen aynı şartlarda yapılır: aynı veri, aynı Türkiye ayrımı,
aynı 5 katlı dizi bazlı bölme (GroupKFold) ve her katta o katın Optuna ayarları.
Güvence: tek tek modellerin bu çalıştırmadaki MAE değerleri, model_sonuclari_katlar.csv ile
karşılaştırılır; aynı çıkmalılar.

Bu betik demoya dokunmaz; sadece sonuç tablosu yazar.
Çıktı : sonuclar/tablolar/hibrit_sonuclari.csv  (yaklaşım × model: ortalama ± std)
        sonuclar/tablolar/hibrit_katlar.csv     (her katın sonucu)
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\hibrit_model.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

UCLU = ["Random Forest", "XGBoost", "LightGBM"]
HIBRIT = "Hibrit (RF + XGBoost + LightGBM ortalaması)"


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))

    satirlar = []
    for yak, girdiler in M.YAKLASIMLAR.items():
        X = egitim[girdiler]
        for k, (tr, te) in enumerate(katlar, 1):
            t0 = time.time()
            tahminler = {}
            for ad in UCLU:
                m = M.model_kur(ad, yak, ayar, k).fit(X.iloc[tr], y[tr])
                tahminler[ad] = m.predict(X.iloc[te])
                satirlar.append(dict(yaklasim=yak, model=ad, kat=k, **M.olc(y[te], tahminler[ad])))
            hib = np.mean([tahminler[a] for a in UCLU], axis=0)
            satirlar.append(dict(yaklasim=yak, model=HIBRIT, kat=k, **M.olc(y[te], hib)))
            print(f"{yak[:1]} kat {k}: hibrit MAE {satirlar[-1]['MAE']:.5f} | XGBoost {satirlar[-3]['MAE']:.5f} "
                  f"({time.time() - t0:.0f} sn)", flush=True)

    kat_df = pd.DataFrame(satirlar)

    # Güvence: tek modeller eski kat sonuçlarıyla aynı mı?
    eski = pd.read_csv(M.TABLO / "model_sonuclari_katlar.csv")
    birles = kat_df[kat_df.model.isin(UCLU)].merge(eski, on=["yaklasim", "model", "kat"], suffixes=("", "_eski"))
    fark = (birles.MAE - birles.MAE_eski).abs().max()
    print(f"\nGüvence – tek modellerin eski sonuçlarla en büyük MAE farkı: {fark:.6f} "
          f"({'AYNI ŞARTLAR' if fark < 1e-3 else 'DİKKAT: FARKLI'})")

    ozet = kat_df.groupby(["yaklasim", "model"], sort=False).agg(
        MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean"), R2=("R2", "mean")).reset_index()
    taban = pd.read_csv(M.TABLO / "model_sonuclari.csv")
    taban_mae = taban.loc[taban.model == "Önceki artçı ortalaması", "MAE"].iloc[0]
    ozet["taban_gore_MAE_iyilesme_%"] = ((taban_mae - ozet.MAE) / taban_mae * 100).round(2)

    # Hibrit, XGBoost'tan kaç katta daha iyi?
    for yak in M.YAKLASIMLAR:
        h = kat_df[(kat_df.yaklasim == yak) & (kat_df.model == HIBRIT)].sort_values("kat").MAE.to_numpy()
        x = kat_df[(kat_df.yaklasim == yak) & (kat_df.model == "XGBoost")].sort_values("kat").MAE.to_numpy()
        print(f"{yak}: hibrit 5 katın {int((h < x).sum())}'inde XGBoost'tan iyi; ortalama fark {np.mean(h - x):+.5f}")

    kat_df.round(5).to_csv(M.TABLO / "hibrit_katlar.csv", index=False, encoding="utf-8-sig")
    ozet.round(5).to_csv(M.TABLO / "hibrit_sonuclari.csv", index=False, encoding="utf-8-sig")
    print("\n--- ÖZET (5 kat ortalaması) ---")
    print(ozet.round(5).to_string(index=False))
    print("Kaydedildi:", M.TABLO / "hibrit_sonuclari.csv")


if __name__ == "__main__":
    main()
