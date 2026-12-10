"""Adım 8 – SHAP analizi (başarı kriteri 4: tahmini en çok etkileyen 5 değişken).

Girdi : veri/islenmis/artcilar_dis_faktorlu.csv, modeller/en_iyi_model_A.joblib, en_iyi_model_B.joblib
Çıktı : sonuclar/tablolar/shap_onemi.csv   her girdinin ortalama |SHAP| değeri ve payı (A ve B)
        sonuclar/tablolar/shap_ornek.csv   B modeli için 2.000 artçılık örnek (arayüzdeki nokta grafiği)
Çalıştırma: .venv\\Scripts\\python.exe kod\\hasan_arayuz\\shap_analizi.py   (B modeli ~1,5 dk sürer)

- SHAP, eğitimde kullanılan bütün artçılar üzerinde (beş Türkiye dizisi hariç; son_model_bes_dizi.py) hesaplanır.
- Girdi önemi = ortalama |SHAP|: girdi, tahmini ortalama kaç büyüklük birimi oynatıyor.
- Permütasyon önemiyle (oznitelik_onemi.csv) sıralama uyumu Spearman korelasyonuyla raporlanır.
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shap_yardimci import AD, grup, katkilar

KOK = Path(__file__).resolve().parents[2]
VERI = KOK / "veri" / "islenmis" / "artcilar_dis_faktorlu.csv"
MODEL = KOK / "modeller"
TABLO = KOK / "sonuclar" / "tablolar"
ORNEK_SAYISI = 2000


def main():
    df = pd.read_csv(VERI, low_memory=False)
    vaka = df.turkiye_vakasi.fillna(df.dizi_id.map({"usp0009hev": "Duzce_1999", "usp000j9rr": "Van_2011"}))
    egitim = df[vaka.isna()].reset_index(drop=True)          # modelin eğitildiği veri (beş Türkiye dizisi hariç)
    print(f"Eğitim verisi: {len(egitim)} artçı, {egitim.dizi_id.nunique()} dizi (beş Türkiye dizisi hariç)")

    parcalar = []
    for h in "AB":
        paket = joblib.load(MODEL / f"en_iyi_model_{h}.joblib")
        t0 = time.time()
        k, baz = katkilar(paket, egitim)
        tahmin = paket["model"].predict(egitim[paket["girdiler"]])
        kontrol = np.abs(baz + k.sum(axis=1) - tahmin).max()
        print(f"\nYaklaşım {h} ({paket['model_adi']}): {time.time() - t0:.0f} sn, "
              f"başlangıç değeri {baz.iloc[0]:.3f}, toplam kontrolü (en büyük fark) {kontrol:.1e}")

        onem = k.abs().mean().astype(float).sort_values(ascending=False)
        tablo = pd.DataFrame({
            "yaklasim": "A (sismik)" if h == "A" else "B (sismik + dış faktör)",
            "model": paket["model_adi"],
            "sira": range(1, len(onem) + 1),
            "girdi": onem.index,
            "aciklama": [AD.get(g, g) for g in onem.index],
            "grup": [grup(g) for g in onem.index],
            "ort_abs_shap": onem.values.round(5),
            "onem_%": (100 * onem / onem.sum()).values.round(1),
        })
        parcalar.append(tablo)
        print("En etkili 5 girdi:")
        for _, r in tablo.head(5).iterrows():
            print(f"  {r.sira}. {r.aciklama:32s} {r.ort_abs_shap:.4f}  (%{r['onem_%']})")

        if h == "B":
            dis = tablo[tablo.grup == "Dış faktör"]
            print(f"Dış faktörlerin toplam payı: %{dis['onem_%'].sum():.1f}; "
                  f"en önemlisi {dis.sira.min()}. sırada ({len(tablo)} girdi içinde)")
            perm = pd.read_csv(TABLO / "oznitelik_onemi.csv")
            birlesik = tablo.merge(perm[["girdi", "sira"]], on="girdi", suffixes=("_shap", "_perm"))
            rho = birlesik[["sira_shap", "sira_perm"]].corr(method="spearman").iloc[0, 1]
            ortak = len(set(tablo.girdi.head(5)) & set(perm.sort_values("sira").girdi.head(5)))
            print(f"Permütasyon önemiyle sıralama uyumu: Spearman ρ = {rho:.2f}; "
                  f"ilk 5'te ortak girdi: {ortak}/5")

            ornek = egitim.sample(ORNEK_SAYISI, random_state=42).index
            o = pd.concat([k.loc[ornek].add_suffix("__shap"),
                           egitim.loc[ornek, paket["girdiler"]].add_suffix("__deger")], axis=1)
            o.round(5).to_csv(TABLO / "shap_ornek.csv", index=False, encoding="utf-8-sig")

    pd.concat(parcalar).to_csv(TABLO / "shap_onemi.csv", index=False, encoding="utf-8-sig")
    print(f"\nKaydedildi: {TABLO / 'shap_onemi.csv'}\n            {TABLO / 'shap_ornek.csv'}")


if __name__ == "__main__":
    main()
