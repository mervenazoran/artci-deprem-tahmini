"""Dış faktörlerin katkısının istatistiksel testi – A (sismik) ve B (sismik + dış faktör) karşılaştırması
(danışman isteği, makale).

Aynı 5 katlı dizi bazlı bölmede, her katın Optuna ayarlarıyla, modelin görmediği test kısımlarında
tahminler (out-of-fold) üretilir. Sonra iki yolla test edilir:
 1) Katlar üzerinden: 5 katın MAE farkları (B − A). Ortalama fark, %95 güven aralığı ve p değeri; hem
    klasik eşleştirilmiş t-testi hem de katların eğitim kısımları örtüştüğü için önerilen düzeltilmiş
    t-testi (Nadeau ve Bengio, 2003).
 2) Diziler üzerinden: 3.627 dizi bütün hâlinde yeniden örneklenerek (küme önyüklemesi, 2.000 tekrar)
    MAE farkının %95 güven aralığı; ayrıca dizi bazında ortalama mutlak sapma farklarına Wilcoxon testi.
Karşılaştırmalar: RF, XGBoost, LightGBM ve hibrit için B − A; ek olarak XGBoost (B) − basit yöntem ve
hibrit (B) − XGBoost (B).

Bu betik demoya dokunmaz.
Çıktı : sonuclar/makale/istatistik_testleri.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\istatistik_testi.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

CIKTI = M.KOK / "sonuclar" / "makale"
UCLU = ["Random Forest", "XGBoost", "LightGBM"]
TEKRAR = 2000


def oof_tahminler(egitim, y, katlar, ayar):
    """Her yaklaşım ve model için görülmemiş veri tahminleri (out-of-fold)."""
    p = {}
    for yak, girdiler in M.YAKLASIMLAR.items():
        X = egitim[girdiler]
        for ad in UCLU + ["Önceki artçı ortalaması"]:
            if ad == "Önceki artçı ortalaması" and yak.startswith("B"):
                continue
            tahmin = np.zeros(len(y))
            for k, (tr, te) in enumerate(katlar, 1):
                m = (M.model_kur(ad, yak, ayar, k) if ad in UCLU else M.OncekiOrtalama()).fit(X.iloc[tr], y[tr])
                tahmin[te] = m.predict(X.iloc[te])
            p[(yak[0], ad)] = tahmin
            print(f"{yak[0]} {ad} tamam", flush=True)
        p[(yak[0], "Hibrit")] = np.mean([p[(yak[0], a)] for a in UCLU], axis=0)
    return p


def kat_testi(h1, h2, katlar):
    """Katların MAE farkları (h1 − h2): klasik ve düzeltilmiş eşleştirilmiş t-testi."""
    d = np.array([h1[te].mean() - h2[te].mean() for _, te in katlar])
    k = len(d)
    n_te = np.mean([len(te) for _, te in katlar]); n_tr = np.mean([len(tr) for tr, _ in katlar])
    ort, var = d.mean(), d.var(ddof=1)
    t_krit = stats.t.ppf(0.975, k - 1)
    se_klasik = np.sqrt(var / k)
    se_duz = np.sqrt((1 / k + n_te / n_tr) * var)          # Nadeau ve Bengio (2003) düzeltmesi
    p_klasik = 2 * stats.t.sf(abs(ort / se_klasik), k - 1) if se_klasik > 0 else np.nan
    p_duz = 2 * stats.t.sf(abs(ort / se_duz), k - 1) if se_duz > 0 else np.nan
    return dict(kat_fark_ort=ort, kat_GA_alt=ort - t_krit * se_duz, kat_GA_ust=ort + t_krit * se_duz,
                p_ttest_klasik=p_klasik, p_ttest_duzeltilmis=p_duz, kat_iyi_sayisi=int((d < 0).sum()))


def dizi_testi(h1, h2, g, rng):
    """Dizi bazında küme önyüklemesi (MAE farkı GA) ve Wilcoxon testi."""
    kod, idx = np.unique(g, return_inverse=True)
    n = np.bincount(idx)
    s1, s2 = np.bincount(idx, weights=h1), np.bincount(idx, weights=h2)
    farklar = []
    for _ in range(TEKRAR):
        w = np.bincount(rng.integers(0, len(kod), len(kod)), minlength=len(kod))
        farklar.append((w @ s1 - w @ s2) / (w @ n))
    dizi_fark = s1 / n - s2 / n
    p_w = stats.wilcoxon(dizi_fark[dizi_fark != 0]).pvalue
    return dict(boot_fark=(s1.sum() - s2.sum()) / n.sum(), boot_GA_alt=np.percentile(farklar, 2.5),
                boot_GA_ust=np.percentile(farklar, 97.5), p_wilcoxon_dizi=p_w)


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))
    p = oof_tahminler(egitim, y, katlar, ayar)
    hata = {k: np.abs(v - y) for k, v in p.items()}
    rng = np.random.default_rng(M.TOHUM)

    karsilastirmalar = [(f"{ad}: B − A", ("B", ad), ("A", ad)) for ad in UCLU + ["Hibrit"]]
    karsilastirmalar += [("XGBoost (B) − basit yöntem", ("B", "XGBoost"), ("A", "Önceki artçı ortalaması")),
                         ("Hibrit (B) − XGBoost (B)", ("B", "Hibrit"), ("B", "XGBoost"))]
    satirlar = []
    for ad, a, b in karsilastirmalar:
        satirlar.append(dict(karsilastirma=ad, MAE_1=hata[a].mean(), MAE_2=hata[b].mean(),
                             **kat_testi(hata[a], hata[b], katlar), **dizi_testi(hata[a], hata[b], g, rng)))
    s = pd.DataFrame(satirlar)
    CIKTI.mkdir(parents=True, exist_ok=True)
    s.to_csv(CIKTI / "istatistik_testleri.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    pd.set_option("display.width", 250)
    print("\n--- SONUÇ (fark < 0: ilk model daha iyi) ---")
    print(s[["karsilastirma", "kat_fark_ort", "kat_GA_alt", "kat_GA_ust", "p_ttest_duzeltilmis", "kat_iyi_sayisi",
             "boot_GA_alt", "boot_GA_ust", "p_wilcoxon_dizi"]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\nKaydedildi:", CIKTI / "istatistik_testleri.csv")


if __name__ == "__main__":
    main()
