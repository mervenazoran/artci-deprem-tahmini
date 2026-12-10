"""Danışman düzeltmeleri sonrası makale şekillerinin güncellenmesi (10 Aralık 2026).

Yalnızca Türkiye testine bağlı iki şekil yeniden çizilir; diğer şekillere dokunulmaz:
  Şekil 4 (belirsizlik): (a) panelindeki Kahramanmaraş aralıkları, beş Türkiye dizisinin eğitimden çıkarıldığı
           modelden (turkiye_bes_dizi.py); (b) paneli değişmez (aynı çapraz doğrulama, yeniden hesaplanır).
  Şekil 7 (Türkiye): üç yerine beş dizi (Kahramanmaraş, İzmit, Düzce, Van, Sisam–İzmir), Yaklaşım B.
Türkçe: sonuclar/makale/sekiller/, İngilizce: sonuclar/makale/figures/
Önce: .venv\\Scripts\\python.exe kod\\merve_model\\turkiye_bes_dizi.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M
import makale_sekil_tablo as T
import makale_figures_en as E

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

DUY = M.KOK / "sonuclar" / "duyarlilik"
SIRA = ["Önceki artçı ortalaması", "Doğrusal regresyon", "Random Forest", "XGBoost", "LightGBM", "Hibrit"]
VAKA = ["Kahramanmaras_2023", "Izmit_1999", "Duzce_1999", "Van_2011", "Sisam_Izmir_2020"]
AD_TR = ["Kahramanmaraş 2023", "İzmit 1999", "Düzce 1999", "Van 2011", "Sisam–İzmir 2020"]
AD_EN = ["Kahramanmaraş 2023", "İzmit 1999", "Düzce 1999", "Van 2011", "Samos–İzmir 2020"]


def turkiye_sekli(s, adlar, etiket, artci, ylabel, kaydet, dosya):
    d = s[s.girdiler == "B"].set_index("deprem")
    renk = ["#BBBBBB", "#8C8C8C", "#7FA7D9", T.MAVI, "#1D4E89", T.TURUNCU]
    x = np.arange(len(VAKA)); w = 0.13
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, m in enumerate(SIRA):
        ax.bar(x + (i - 2.5) * w, [d.loc[v, m] for v in VAKA], w, color=renk[i], label=etiket[m])
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\n({int(d.loc[v, 'n'])} {artci})" for a, v in zip(adlar, VAKA)])
    ax.set_ylabel(ylabel); ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 0.5)
    kaydet(fig, dosya)


def main():
    s = pd.read_csv(DUY / "turkiye_bes_dizi.csv")
    turkiye_sekli(s, AD_TR, T.MODEL_TR, "artçı", "Ortalama mutlak hata (MAE)", T.kaydet, "sekil_5_turkiye")
    turkiye_sekli(s, AD_EN, E.MODEL_EN, "aftershocks", "Mean absolute error (MAE)", E.kaydet, "fig_7_turkiye")

    # Şekil 4: (a) için beş dizili modelin Kahramanmaraş aralıkları, eski dosya biçiminde geçici klasöre yazılır
    a = pd.read_csv(DUY / "turkiye_bes_dizi_artcilar.csv")
    a = a[a.girdiler == "B"].rename(columns={"vaka": "turkiye_vakasi"}).assign(yaklasim=T.YAK_B)
    gecici = Path(tempfile.mkdtemp())
    a.to_csv(gecici / "quantile_turkiye_artcilar.csv", index=False)
    T.MK = gecici; E.MK = gecici          # yalnız okuma yolu değişir; kayıt klasörleri (SK, FK) aynı kalır
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))
    alt, _, ust = T.quantile_oof(egitim, y, katlar, ayar)
    print(T.sekil_belirsizlik(y, alt, ust))
    E.fig_uncertainty(y, alt, ust)


if __name__ == "__main__":
    main()
