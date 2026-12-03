"""Belirsizlik analizi – LightGBM quantile regresyonu ile %90'lık tahmin aralıkları (danışman isteği, makale).

Her artçı için üç tahmin üretilir: alt sınır (q = 0,05), ortanca (q = 0,50) ve üst sınır (q = 0,95).
Değerlendirme modelleme.py ile aynı şartlarda yapılır: aynı veri, aynı Türkiye ayrımı, aynı 5 katlı dizi
bazlı bölme ve her katta o katın LightGBM için bulunan Optuna ayarları (sadece amaç fonksiyonu quantile).

Ölçütler:
  PICP : gerçek değerin aralığa düşme oranı (hedef ≈ 0,90)
  MPIW : aralığın ortalama genişliği (büyüklük birimi)
  MAE, RMSE : ortanca tahminin sapması
Ayrıca M ≥ 6 artçılar için PICP ayrıca hesaplanır (büyük artçılar aralıkta kalıyor mu?).
Türkiye depremleri: bütün eğitim verisiyle eğitilen modelle ayrıca değerlendirilir.

Bu betik demoya dokunmaz.
Çıktı : sonuclar/makale/quantile_katlar.csv, quantile_ozet.csv, quantile_turkiye.csv,
        quantile_turkiye_artcilar.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\quantile_model.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

CIKTI = M.KOK / "sonuclar" / "makale"
QUANTILLER = {"alt": 0.05, "orta": 0.50, "ust": 0.95}
BUYUK = 6.0


def lgbm_ayar(ayar, yak, kat=None):
    a = ayar[yak]["LightGBM"]
    return dict(a["katlar"][kat - 1] if kat else a["son"])


def quantile_tahmin(p, X_tr, y_tr, X_te):
    out = {}
    for ad, q in QUANTILLER.items():
        m = M.kur("LightGBM", {**p, "objective": "quantile", "alpha": q}).fit(X_tr, y_tr)
        out[ad] = m.predict(X_te)
    # nadir de olsa alt/üst sınır yer değiştirebilir (quantile crossing); sıralayarak düzeltilir
    s = np.sort(np.vstack([out["alt"], out["orta"], out["ust"]]), axis=0)
    capraz = int((out["alt"] > out["ust"]).sum())
    return s[0], s[1], s[2], capraz


def olcutler(y, alt, orta, ust):
    icinde = (y >= alt) & (y <= ust)
    buyuk = y >= BUYUK
    return dict(PICP=float(icinde.mean()), MPIW=float(np.mean(ust - alt)),
                MAE=float(np.mean(np.abs(orta - y))), RMSE=float(np.sqrt(np.mean((orta - y) ** 2))),
                PICP_M6=float(icinde[buyuk].mean()) if buyuk.any() else np.nan, n=len(y), n_M6=int(buyuk.sum()))


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    turkiye = df[df["turkiye_vakasi"].notna()].copy()
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))
    CIKTI.mkdir(parents=True, exist_ok=True)

    kat_satir, tr_ozet, tr_artci = [], [], []
    for yak, girdiler in M.YAKLASIMLAR.items():
        X = egitim[girdiler]
        for k, (tr, te) in enumerate(katlar, 1):
            t0 = time.time()
            alt, orta, ust, capraz = quantile_tahmin(lgbm_ayar(ayar, yak, k), X.iloc[tr], y[tr], X.iloc[te])
            o = olcutler(y[te], alt, orta, ust)
            kat_satir.append(dict(yaklasim=yak, kat=k, capraz=capraz, **o))
            print(f"{yak[:1]} kat {k}: PICP {o['PICP']:.3f} | MPIW {o['MPIW']:.3f} | MAE {o['MAE']:.4f} | "
                  f"M≥6 PICP {o['PICP_M6']:.3f} ({time.time() - t0:.0f} sn)", flush=True)

        # Türkiye: bütün eğitim verisiyle eğitilen son modeller
        alt, orta, ust, _ = quantile_tahmin(lgbm_ayar(ayar, yak), X, y, turkiye[girdiler])
        t = turkiye.assign(alt=alt, orta=orta, ust=ust, yaklasim=yak)
        for vaka, d in t.groupby("turkiye_vakasi"):
            o = olcutler(d[M.HEDEF].to_numpy(), d.alt.to_numpy(), d.orta.to_numpy(), d.ust.to_numpy())
            tr_ozet.append(dict(yaklasim=yak, deprem=vaka, **o))
        tr_artci.append(t[["yaklasim", "turkiye_vakasi", "artci_zaman", "zaman_farki_saat", M.HEDEF, "alt", "orta", "ust"]])

    kat_df = pd.DataFrame(kat_satir)
    ozet = kat_df.groupby("yaklasim", sort=False).agg(
        PICP=("PICP", "mean"), PICP_std=("PICP", "std"), MPIW=("MPIW", "mean"), MPIW_std=("MPIW", "std"),
        MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean"), PICP_M6=("PICP_M6", "mean"),
        capraz=("capraz", "sum")).reset_index()

    kat_df.round(5).to_csv(CIKTI / "quantile_katlar.csv", index=False, encoding="utf-8-sig")
    ozet.round(5).to_csv(CIKTI / "quantile_ozet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tr_ozet).round(4).to_csv(CIKTI / "quantile_turkiye.csv", index=False, encoding="utf-8-sig")
    pd.concat(tr_artci).round(3).to_csv(CIKTI / "quantile_turkiye_artcilar.csv", index=False, encoding="utf-8-sig")

    print("\n--- ÇAPRAZ DOĞRULAMA ÖZETİ (5 kat ortalaması) ---")
    print(ozet.round(4).to_string(index=False))
    print("\n--- TÜRKİYE DEPREMLERİ ---")
    print(pd.DataFrame(tr_ozet).round(3).to_string(index=False))
    el = pd.concat(tr_artci)
    el = el[(el.turkiye_vakasi == "Kahramanmaras_2023") & (el[M.HEDEF] >= 7)]
    print("\n--- ELBİSTAN (M 7,5) ---")
    print(el[["yaklasim", M.HEDEF, "alt", "orta", "ust"]].round(2).to_string(index=False))
    print("\nKaydedildi:", CIKTI)


if __name__ == "__main__":
    main()
