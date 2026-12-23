"""SHAP yardımcıları: shap_analizi.py ve app.py ortak kullanır.

SHAP (Lundberg ve Lee, 2017; ağaçlar için TreeSHAP: Lundberg vd., 2020) bir tahmini girdilerin
katkılarına ayırır:   tahmin = başlangıç değeri + katkı_1 + katkı_2 + ... + katkı_17
Başlangıç değeri, modelin eğitim verisindeki ortalama tahminidir. Pozitif katkı tahmini yükseltir,
negatif katkı düşürür.

Hesap, XGBoost ve LightGBM'in kendi içindeki kesin TreeSHAP uygulamasıyla yapılır
(XGBoost: pred_contribs=True, LightGBM: pred_contrib=True). Bu yüzden ayrı bir "shap" paketi
kurmak gerekmez. Random Forest için "shap" paketi kuruluysa o kullanılır.
"""
import numpy as np
import pandas as pd

# Girdilerin okunur adları ve grupları (sonuclar/tablolar/oznitelik_onemi.csv ile aynı)
AD = {
    "onceki_ort": "Önceki artçıların ortalaması",
    "artci_derinlik": "Artçı derinliği (km)",
    "ana_buyukluk": "Ana deprem büyüklüğü",
    "zaman_farki_saat": "Ana depremden geçen süre (saat)",
    "onceki_artcidan_saat": "Önceki artçıdan geçen süre",
    "ana_enlem": "Ana deprem enlemi",
    "onceki_sayi": "Önceki artçı sayısı",
    "uzaklik_km": "Ana depreme uzaklık (km)",
    "ana_boylam": "Ana deprem boylamı",
    "ana_derinlik": "Ana deprem derinliği (km)",
    "onceki_max": "Önceki en büyük artçı",
    "ay_evresi": "Ay evresi",
    "ay_uzaklik_km": "Ay'ın Dünya'ya uzaklığı (km)",
    "gelgit_ugal": "Gelgit kuvveti (µGal)",
    "sicaklik": "Sıcaklık (°C)",
    "basinc": "Deniz seviyesi basıncı (hPa)",
    "yagis": "Yağış (mm)",
}
DIS_FAKTOR = {"ay_evresi", "ay_uzaklik_km", "gelgit_ugal", "sicaklik", "basinc", "yagis"}


def grup(girdi):
    return "Dış faktör" if girdi in DIS_FAKTOR else "Sismik"


def katkilar(paket, X):
    """paket: modeller/en_iyi_model_*.joblib içeriği ({"model", "girdiler", ...}).
    X: girdileri içeren tablo (fazla sütun olabilir).
    Dönüş: (katkı tablosu [satır x girdi], başlangıç değerleri [satır])."""
    model, girdiler = paket["model"], paket["girdiler"]
    X = X[girdiler].astype(float)
    ad = type(model).__name__
    if ad.startswith("XGB"):
        import xgboost as xgb
        k = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    elif ad.startswith("LGBM"):
        k = np.asarray(model.predict(X, pred_contrib=True))
    else:
        try:
            import shap
        except ImportError as hata:
            raise RuntimeError(f"{ad} için SHAP hesabı 'shap' paketini gerektirir: pip install shap") from hata
        aciklayici = shap.TreeExplainer(model)
        deger = aciklayici.shap_values(X)
        baz = np.full((len(X), 1), float(np.ravel(aciklayici.expected_value)[0]))
        k = np.hstack([deger, baz])
    return pd.DataFrame(k[:, :-1], columns=girdiler, index=X.index), pd.Series(k[:, -1], index=X.index)


def tek_tahmin(paket, satir):
    """Tek bir tahminin açıklaması.
    Dönüş: (başlangıç, [(girdi, değeri, katkısı), ...] katkının büyüklüğüne göre sıralı, tahmin)"""
    X = pd.DataFrame([satir])[paket["girdiler"]]
    k, baz = katkilar(paket, X)
    baslangic = float(baz.iloc[0])
    parcalar = sorted(zip(paket["girdiler"], X.iloc[0].tolist(), k.iloc[0].tolist()),
                      key=lambda p: -abs(p[2]))
    return baslangic, parcalar, baslangic + float(k.iloc[0].sum())
