"""Demodaki son model – beş Türkiye dizisi (Kahramanmaraş 2023, İzmit 1999, Düzce 1999, Van 2011,
Sisam–İzmir 2020) eğitimden çıkarılarak yeniden eğitilir.

modelleme.py son modeli yalnız ilk üç Türkiye dizisini çıkararak kaydeder. Düzce ve Van sonradan teste
eklendiği için (turkiye_bes_dizi.py) demoda bu iki dizinin de gösterilebilmesi için son model burada beş
dizi hariç, aynı model türü (XGBoost) ve aynı Optuna "son" ayarlarıyla yeniden eğitilir. Bu model,
turkiye_bes_dizi.py'deki XGBoost modeliyle aynıdır; demodaki Türkiye sonuçları Tablo 9 / Tablo 5.6 ile örtüşür.
Çapraz doğrulama sonuçlarına dokunmaz.

Çıktı : modeller/en_iyi_model_A.joblib, modeller/en_iyi_model_B.joblib (üzerine yazar)
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\son_model_bes_dizi.py   (modelleme.py'den sonra)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import joblib
import numpy as np
import pandas as pd

EK = {"usp0009hev": "Duzce_1999", "usp000j9rr": "Van_2011"}   # turkiye_bes_dizi.py ile aynı
MODEL_ADI = "XGBoost"                                          # modelleme.py'nin Yaklaşım B için seçtiği model


def main():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    vaka = df["turkiye_vakasi"].fillna(df["dizi_id"].map(EK))
    egitim = df[vaka.isna()].reset_index(drop=True)
    test = df[vaka.notna()]
    y = egitim[M.HEDEF].to_numpy()
    print(f"Eğitim: {len(egitim)} artçı, {egitim.dizi_id.nunique()} dizi | dışarıda: {vaka.value_counts().to_dict()}")
    M.MODEL.mkdir(exist_ok=True)
    for yak, girdiler in M.YAKLASIMLAR.items():
        m = M.model_kur(MODEL_ADI, yak, ayar).fit(egitim[girdiler], y)
        p = m.predict(test[girdiler])
        print(f"{yak}: eğitim MAE {np.mean(np.abs(m.predict(egitim[girdiler]) - y)):.3f} | "
              f"beş Türkiye dizisi MAE {np.mean(np.abs(p - test[M.HEDEF].to_numpy())):.3f}")
        joblib.dump(dict(model=m, model_adi=MODEL_ADI, girdiler=girdiler, yaklasim=yak,
                         ayar="Optuna" if ayar else "sabit", parametreler=m.get_params(),
                         egitimden_cikarilan="beş Türkiye dizisi"),
                    M.MODEL / f"en_iyi_model_{yak[0]}.joblib")
        print(f"Kaydedildi: en_iyi_model_{yak[0]}.joblib")


if __name__ == "__main__":
    main()
