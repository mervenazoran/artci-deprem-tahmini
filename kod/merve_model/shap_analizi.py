"""SHAP analizi – XGBoost (Yaklaşım B) için en etkili değişkenler (danışman isteği, başarı kriteri 4, makale).

Permütasyon önemiyle aynı mantıkta yapılır: aynı 5 katlı dizi bazlı bölme; her katta model o katın Optuna
ayarlarıyla eğitim kısmında eğitilir ve SHAP değerleri modelin GÖRMEDİĞİ test kısmında hesaplanır (TreeSHAP).
Genel önem = |SHAP| ortalaması. Ayrıca Elbistan artçısı (Kahramanmaraş 2023, M 7,5) için, demodaki son modelle
(beş Türkiye dizisi hariç bütün veri) tek tahmin açıklaması çıkarılır.

Bu betik demoya dokunmaz.
Çıktı : sonuclar/makale/shap_onem.csv, shap_elbistan.csv, shap_onem.png, shap_ozet.png
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\shap_analizi.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold

CIKTI = M.KOK / "sonuclar" / "makale"
YAK = "B (sismik + dış faktör)"
MODEL = "XGBoost"


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    turkiye = df[df["turkiye_vakasi"].notna()].copy()
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    girdiler = M.YAKLASIMLAR[YAK]
    X, y, g = egitim[girdiler], egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()

    shap_deg = np.zeros((len(X), len(girdiler)))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=M.KAT).split(X, y, g), 1):
        m = M.model_kur(MODEL, YAK, ayar, k).fit(X.iloc[tr], y[tr])
        shap_deg[te] = shap.TreeExplainer(m).shap_values(X.iloc[te])
        print(f"Kat {k} tamam", flush=True)

    ort = np.abs(shap_deg).mean(0)
    tablo = pd.DataFrame({"girdi": girdiler, "aciklama": [M.ACIKLAMA[c] for c in girdiler],
                          "grup": ["Dış faktör" if c in M.DIS else "Sismik" for c in girdiler],
                          "ortalama_abs_SHAP": ort}).sort_values("ortalama_abs_SHAP", ascending=False)
    tablo["pay_%"] = tablo.ortalama_abs_SHAP / tablo.ortalama_abs_SHAP.sum() * 100
    tablo.insert(0, "shap_sira", range(1, len(tablo) + 1))
    perm = pd.read_csv(M.TABLO / "oznitelik_onemi.csv")[["girdi", "sira"]].rename(columns={"sira": "permutasyon_sira"})
    tablo = tablo.merge(perm, on="girdi", how="left")
    CIKTI.mkdir(parents=True, exist_ok=True)
    tablo.round(5).to_csv(CIKTI / "shap_onem.csv", index=False, encoding="utf-8-sig")

    # Grafik 1: ortalama |SHAP| çubukları
    t = tablo.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(t.aciklama, t.ortalama_abs_SHAP, color=["#D9822B" if gr == "Dış faktör" else "#4C78A8" for gr in t.grup])
    ax.set_xlabel("Ortalama |SHAP değeri| (büyüklük birimi)")
    ax.set_title("XGBoost (Yaklaşım B): girdilerin ortalama etkisi")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#4C78A8", label="Sismik"), Patch(color="#D9822B", label="Dış faktör")], loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(CIKTI / "shap_onem.png", dpi=200); plt.close(fig)

    # Grafik 2: SHAP özet (beeswarm) grafiği
    shap.summary_plot(shap_deg, X.rename(columns=M.ACIKLAMA), show=False, max_display=12)
    plt.gcf().set_size_inches(9, 6.5); plt.tight_layout()
    plt.savefig(CIKTI / "shap_ozet.png", dpi=200); plt.close("all")

    # Elbistan: demodaki son model (modeller/en_iyi_model_B.joblib; beş Türkiye dizisi hariç eğitildi,
    # son_model_bes_dizi.py) ile tek tahmin açıklaması
    import joblib
    son = joblib.load(M.KOK / "modeller" / "en_iyi_model_B.joblib")["model"]
    el = turkiye[(turkiye.turkiye_vakasi == "Kahramanmaras_2023") & (turkiye[M.HEDEF] >= 7)]
    ex = shap.TreeExplainer(son)
    sv = ex.shap_values(el[girdiler])[0]
    beklenen = float(np.ravel(ex.expected_value)[0])
    el_tab = pd.DataFrame({"girdi": girdiler, "aciklama": [M.ACIKLAMA[c] for c in girdiler],
                           "deger": el[girdiler].iloc[0].to_numpy(), "SHAP": sv}).sort_values("SHAP", key=np.abs, ascending=False)
    el_tab.round(4).to_csv(CIKTI / "shap_elbistan.csv", index=False, encoding="utf-8-sig")

    print("\n--- SHAP ÖNEMİ (ilk 10) ---")
    print(tablo.head(10)[["shap_sira", "aciklama", "grup", "ortalama_abs_SHAP", "pay_%", "permutasyon_sira"]]
          .round(4).to_string(index=False))
    print(f"\nDış faktörlerin toplam SHAP payı: %{tablo[tablo.grup == 'Dış faktör']['pay_%'].sum():.1f}")
    print(f"\n--- ELBİSTAN: gerçek {el[M.HEDEF].iloc[0]:.1f} · tahmin {son.predict(el[girdiler])[0]:.2f} · "
          f"başlangıç (ortalama tahmin) {beklenen:.2f} ---")
    print(el_tab.head(8).round(3).to_string(index=False))
    print("\nKaydedildi:", CIKTI)


if __name__ == "__main__":
    main()
