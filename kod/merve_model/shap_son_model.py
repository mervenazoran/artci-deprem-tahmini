"""SHAP – demodaki son model ile (makaledeki Tablo 8 ve Şekil 6 için).

Demo ile aynı hesap (kod/hasan_arayuz/shap_analizi.py): demodaki son XGBoost (B) modeli
(modeller/en_iyi_model_B.joblib, son_model_bes_dizi.py: beş Türkiye dizisi hariç bütün veriyle eğitilmiş)
bütün eğitim artçıları
üzerinde TreeSHAP ile açıklanır. Genel önem = ortalama |SHAP|.
Permütasyon sırası, çapraz doğrulamadaki permütasyon öneminden (sonuclar/tablolar/oznitelik_onemi.csv) gelir.

Bu betik demoya dokunmaz.
Çıktı : sonuclar/makale/shap_onem_son_model.csv
        sonuclar/makale/shap_degerleri_son_model.npy (Şekil 6b için, satır = eğitim artçısı)
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\shap_son_model.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import joblib
import numpy as np
import pandas as pd
import shap

CIKTI = M.KOK / "sonuclar" / "makale"


def son_model_shap():
    """Demodaki son XGBoost (B) modeli, eğitim verisi ve SHAP değerleri."""
    paket = joblib.load(M.KOK / "modeller" / "en_iyi_model_B.joblib")
    df = pd.read_csv(M.VERI, low_memory=False)
    vaka = df["turkiye_vakasi"].fillna(df["dizi_id"].map({"usp0009hev": "Duzce_1999", "usp000j9rr": "Van_2011"}))
    egitim = df[vaka.isna()].reset_index(drop=True)          # modelin eğitildiği veri (beş Türkiye dizisi hariç)
    X = egitim[paket["girdiler"]].astype(float)
    return paket, X, shap.TreeExplainer(paket["model"]).shap_values(X)


def main():
    paket, X, sv = son_model_shap()
    girdiler = paket["girdiler"]
    ort = np.abs(sv).mean(0)
    tablo = pd.DataFrame({"girdi": girdiler, "aciklama": [M.ACIKLAMA[c] for c in girdiler],
                          "grup": ["Dış faktör" if c in M.DIS else "Sismik" for c in girdiler],
                          "ortalama_abs_SHAP": ort}).sort_values("ortalama_abs_SHAP", ascending=False)
    tablo["pay_%"] = tablo.ortalama_abs_SHAP / tablo.ortalama_abs_SHAP.sum() * 100
    tablo.insert(0, "shap_sira", range(1, len(tablo) + 1))
    perm = pd.read_csv(M.TABLO / "oznitelik_onemi.csv")[["girdi", "sira"]].rename(columns={"sira": "permutasyon_sira"})
    tablo = tablo.merge(perm, on="girdi", how="left")
    tablo.round(5).to_csv(CIKTI / "shap_onem_son_model.csv", index=False, encoding="utf-8-sig")
    np.save(CIKTI / "shap_degerleri_son_model.npy", sv)
    print(f"Model: {paket.get('model_adi', type(paket['model']).__name__)}, {len(X)} eğitim artçısı")
    print(tablo[["shap_sira", "aciklama", "ortalama_abs_SHAP", "pay_%", "permutasyon_sira"]].round(4).to_string(index=False))
    print(f"Dış faktörlerin toplam payı: %{tablo[tablo.grup == 'Dış faktör']['pay_%'].sum():.1f}")


if __name__ == "__main__":
    main()
