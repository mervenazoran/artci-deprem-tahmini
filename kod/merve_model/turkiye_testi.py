"""Türkiye depremlerinde bağımsız test – her model, her deprem ayrı ayrı (danışman isteği, makale).

Kahramanmaraş 2023, İzmit 1999 ve Sisam–İzmir 2020 dizileri eğitimden, Optuna ayar aramasından ve öznitelik
öneminden tamamen ayrı tutulmuştur. Burada her model, Türkiye dışındaki bütün eğitim verisiyle (Optuna'nın
"son" ayarlarıyla, demodaki modelle aynı yöntemle) eğitilir ve üç dizide ayrı ayrı test edilir.
Modeller: basit yöntem (önceki artçıların ortalaması), doğrusal regresyon, Random Forest, XGBoost, LightGBM ve
hibrit (RF + XGBoost + LightGBM tahminlerinin ortalaması). Her model A (sismik) ve B (sismik + dış faktör)
yaklaşımlarıyla ayrı eğitilir. Her artçı yalnızca kendisinden önce bilinen bilgilerle tahmin edilir.

Bu betik demoya dokunmaz.
Çıktı : sonuclar/makale/turkiye_modeller.csv   (yaklaşım × model × deprem: n, MAE, RMSE, basit yönteme göre iyileşme)
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\turkiye_testi.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import numpy as np
import pandas as pd

CIKTI = M.KOK / "sonuclar" / "makale"
UCLU = ["Random Forest", "XGBoost", "LightGBM"]
ADLAR = {"Izmit_1999": "İzmit 1999", "Kahramanmaras_2023": "Kahramanmaraş 2023", "Sisam_Izmir_2020": "Sisam–İzmir 2020"}


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    turkiye = df[df["turkiye_vakasi"].notna()].copy()
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y = egitim[M.HEDEF].to_numpy()

    satirlar = []
    for yak, girdiler in M.YAKLASIMLAR.items():
        X, Xt = egitim[girdiler], turkiye[girdiler]
        tahmin = {}
        for ad, kur in M.modeller().items():
            if ad == "Önceki artçı ortalaması" and yak.startswith("B"):
                continue
            m = (M.model_kur(ad, yak, ayar) if ad in UCLU else kur()).fit(X, y)
            tahmin[ad] = m.predict(Xt)
        tahmin["Hibrit"] = np.mean([tahmin[a] for a in UCLU], axis=0)
        if yak.startswith("B"):          # basit yöntem girdi kullanmaz; A ve B'de aynıdır
            tahmin["Önceki artçı ortalaması"] = OncekiB
        else:
            OncekiB = tahmin["Önceki artçı ortalaması"]
        for ad, p in tahmin.items():
            for vaka in list(ADLAR) + ["Hepsi"]:
                maske = np.ones(len(turkiye), bool) if vaka == "Hepsi" else (turkiye.turkiye_vakasi == vaka).to_numpy()
                yt, pt = turkiye[M.HEDEF].to_numpy()[maske], p[maske]
                satirlar.append(dict(yaklasim=yak, model=ad, deprem=ADLAR.get(vaka, "Üç deprem birlikte"),
                                     n=int(maske.sum()), MAE=float(np.mean(np.abs(pt - yt))),
                                     RMSE=float(np.sqrt(np.mean((pt - yt) ** 2)))))

    s = pd.DataFrame(satirlar)
    taban = s[s.model == "Önceki artçı ortalaması"].set_index(["yaklasim", "deprem"]).MAE
    s["basit_gore_iyilesme_%"] = [(taban[(a, d)] - m) / taban[(a, d)] * 100 for a, d, m in zip(s.yaklasim, s.deprem, s.MAE)]
    CIKTI.mkdir(parents=True, exist_ok=True)
    s.round(4).to_csv(CIKTI / "turkiye_modeller.csv", index=False, encoding="utf-8-sig")

    for yak in M.YAKLASIMLAR:
        t = s[s.yaklasim == yak].pivot(index="model", columns="deprem", values="MAE")
        t = t.reindex(["Önceki artçı ortalaması", "Doğrusal regresyon", "Random Forest", "XGBoost", "LightGBM", "Hibrit"])
        print(f"\n--- {yak} · MAE ---")
        print(t[["Kahramanmaraş 2023", "İzmit 1999", "Sisam–İzmir 2020", "Üç deprem birlikte"]].round(3).to_string())
    print("\nKaydedildi:", CIKTI / "turkiye_modeller.csv")


if __name__ == "__main__":
    main()
