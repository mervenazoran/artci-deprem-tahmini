"""English-labelled figures for the English version of the article.

Same data and the same calculations as makale_sekil_tablo.py (Turkish figures); only the labels are English.
The quantile and SHAP out-of-fold predictions are recomputed with the same 5-fold sequence-based split and the
same Optuna settings, so the numbers are identical to the Turkish figures.

This script does not touch the demo or the Turkish figures.
Output : sonuclar/makale/figures/fig_*.png (300 dpi; no titles inside the figures, captions are in the article)
Run    : .venv\\Scripts\\python.exe kod\\merve_model\\makale_figures_en.py
"""
import sys
import joblib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M
import makale_sekil_tablo as T          # reuse quantile_oof and constants

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold

MK = T.MK
FK = MK / "figures"
MAVI, TURUNCU, GRI, KIRMIZI = T.MAVI, T.TURUNCU, T.GRI, T.KIRMIZI
YAK_B, YAK_A = T.YAK_B, T.YAK_A
MODEL_EN = {"Önceki artçı ortalaması": "Simple method", "Doğrusal regresyon": "Linear regression",
            "Random Forest": "Random Forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Hibrit": "Hybrid"}
DEPREM_EN = {"Kahramanmaraş 2023": "Kahramanmaraş 2023", "İzmit 1999": "İzmit 1999", "Sisam–İzmir 2020": "Samos–İzmir 2020"}
GIRDI_EN = {
    "ana_buyukluk": "Mainshock magnitude", "ana_derinlik": "Mainshock depth (km)", "ana_enlem": "Mainshock latitude",
    "ana_boylam": "Mainshock longitude", "artci_derinlik": "Aftershock depth (km)",
    "zaman_farki_saat": "Time since mainshock (h)", "uzaklik_km": "Distance to mainshock (km)",
    "onceki_sayi": "Number of previous aftershocks", "onceki_ort": "Mean of previous aftershocks",
    "onceki_max": "Largest previous aftershock", "onceki_artcidan_saat": "Time since previous aftershock (h)",
    "ay_evresi": "Lunar phase (0 = new, 0.5 = full)", "ay_uzaklik_km": "Earth–Moon distance (km)",
    "gelgit_ugal": "Tidal acceleration (µGal)", "sicaklik": "Temperature (°C)",
    "basinc": "Sea-level pressure (hPa)", "yagis": "Precipitation (mm)",
}
SAAT_ETIKET = ["6 min", "1 h", "10 h", "100 h", "30 days"]


def kaydet(fig, ad):
    fig.savefig(FK / f"{ad}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Figure:", ad)


def fig_workflow():
    adimlar = [("Data collection", "USGS ComCat · January 1980–June 2026\nM≥4.5 · 268,234 records"),
               ("Mainshock–aftershock identification", "M≥6 mainshocks · Gardner–Knopoff distance\n30 days · largest-mainshock rule"),
               ("Feature computation", "11 seismic features (leakage-free)\n+ 6 external factors (Moon, tides, weather)"),
               ("Modeling", "Simple method · Linear regression · Random Forest\nXGBoost · LightGBM · Hybrid · Optuna (nested CV)"),
               ("Evaluation", "Sequence-based 5-fold cross-validation · MAE, RMSE, R²\nQuantile regression (PICP, MPIW) · SHAP · statistical tests"),
               ("Independent test", "Kahramanmaraş 2023 · İzmit 1999 · Samos–İzmir 2020\n(fully excluded from training)")]
    fig, ax = plt.subplots(figsize=(7, 8.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, len(adimlar) * 1.4); ax.axis("off")
    for i, (baslik, alt) in enumerate(adimlar):
        yy = (len(adimlar) - 1 - i) * 1.4 + 0.15
        ax.add_patch(FancyBboxPatch((0.6, yy), 8.8, 1.0, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#EEF3FA", ec=MAVI, lw=1.2))
        ax.text(5, yy + 0.68, f"{i + 1}. {baslik}", ha="center", va="center", fontsize=11, fontweight="bold", color="#1B2430")
        ax.text(5, yy + 0.32, alt, ha="center", va="center", fontsize=8.6, color="#333")
        if i < len(adimlar) - 1:
            ax.annotate("", xy=(5, yy - 0.37), xytext=(5, yy + 0.02), arrowprops=dict(arrowstyle="-|>", color=MAVI, lw=1.4))
    kaydet(fig, "fig_1_workflow")


def fig_dataset(art):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.hist(art.artci_buyukluk, bins=np.arange(4.45, 8.0, 0.1), color=MAVI, edgecolor="white")
    a1.set_yscale("log"); a1.set_xlabel("Aftershock magnitude (M)"); a1.set_ylabel("Number of aftershocks (log scale)")
    a1.set_title("(a) Distribution of aftershock magnitudes", loc="left", fontsize=10)
    saat = np.sort(art.zaman_farki_saat.clip(lower=0.01).to_numpy())
    oran = np.arange(1, len(saat) + 1) / len(saat) * 100
    a2.plot(saat, oran, color=MAVI, lw=2)
    for s_, et in [(24, "1 day"), (168, "1 week")]:
        v = (saat <= s_).mean() * 100
        a2.plot([s_, s_], [0, v], color="#777", ls=":", lw=1); a2.plot(s_, v, "o", color=MAVI, ms=5)
        a2.text(s_ * 0.8, v + 3, f"{et}: {v:.0f}%", ha="right", fontsize=8.5)
    a2.set_xscale("log"); a2.set_xlabel("Time since mainshock (log scale)"); a2.set_ylabel("Cumulative share of aftershocks (%)")
    a2.set_xticks([0.1, 1, 10, 100, 720]); a2.set_xticklabels(SAAT_ETIKET)
    a2.set_ylim(0, 102); a2.grid(alpha=0.3)
    a2.set_title("(b) Cumulative distribution of aftershocks in time", loc="left", fontsize=10)
    fig.tight_layout(); kaydet(fig, "fig_2_dataset")


def fig_models(t2):
    sira = ["Önceki artçı ortalaması", "Doğrusal regresyon", "Random Forest", "XGBoost", "LightGBM", "Hibrit"]
    x = np.arange(len(sira)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for j, (yak, renk, et) in enumerate([(YAK_A, GRI, "A: seismic features"), (YAK_B, MAVI, "B: seismic + external factors")]):
        d = t2[t2.yaklasim == yak].set_index("model").reindex(sira)
        ax.bar(x + (j - 0.5) * w, d.MAE, w, yerr=d.MAE_std, capsize=3, color=renk, label=et, error_kw=dict(lw=0.9))
    ax.set_xticks(x); ax.set_xticklabels(["Simple\nmethod", "Linear\nregression", "Random\nForest", "XGBoost", "LightGBM", "Hybrid\n(average)"])
    ax.set_ylim(0.24, 0.31); ax.set_ylabel("Mean absolute error (MAE)")
    ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", alpha=0.3)
    kaydet(fig, "fig_3_model_comparison")


def fig_uncertainty(y, alt, ust):
    kumeler = [(4.5, 5.0, "4.5–5.0"), (5.0, 5.5, "5.0–5.5"), (5.5, 6.0, "5.5–6.0"), (6.0, 9.9, "≥6.0")]
    picp, n = [], []
    for a, b, _ in kumeler:
        m = (y >= a) & (y < b)
        picp.append(((y[m] >= alt[m]) & (y[m] <= ust[m])).mean() * 100); n.append(int(m.sum()))
    tr = pd.read_csv(MK / "quantile_turkiye_artcilar.csv")
    km = tr[(tr.yaklasim == YAK_B) & (tr.turkiye_vakasi == "Kahramanmaras_2023")].sort_values("zaman_farki_saat")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    xs = km.zaman_farki_saat.clip(lower=0.05)
    a1.fill_between(xs, km.alt, km.ust, color=MAVI, alpha=0.18, step="mid", label="90% prediction interval")
    a1.plot(xs, km.orta, "x", color=MAVI, ms=5, label="Median prediction")
    icinde = (km[M.HEDEF] >= km.alt) & (km[M.HEDEF] <= km.ust)
    a1.plot(xs[icinde], km[M.HEDEF][icinde], "o", color="#333", ms=4, label="Observed (inside interval)")
    a1.plot(xs[~icinde], km[M.HEDEF][~icinde], "o", color=KIRMIZI, ms=5, label="Observed (outside interval)")
    a1.set_xscale("log"); a1.set_xticks([0.1, 1, 10, 100, 720]); a1.set_xticklabels(SAAT_ETIKET)
    a1.set_xlabel("Time since mainshock"); a1.set_ylabel("Aftershock magnitude (M)")
    a1.set_title("(a) Kahramanmaraş 2023: prediction intervals", loc="left", fontsize=10); a1.legend(frameon=False, fontsize=8)
    bar = a2.bar([k[2] for k in kumeler], picp, color=[MAVI, MAVI, TURUNCU, KIRMIZI])
    a2.axhline(90, color="#333", ls="--", lw=1); a2.text(3.45, 91.5, "target 90%", ha="right", fontsize=8)
    for b, v, nn in zip(bar, picp, n):
        a2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%\n(n={nn:,})", ha="center", fontsize=8)
    a2.set_ylim(0, 112); a2.set_xlabel("Observed aftershock magnitude"); a2.set_ylabel("Coverage, PICP (%)")
    a2.set_title("(b) PICP by magnitude class (cross-validation)", loc="left", fontsize=10)
    fig.tight_layout(); kaydet(fig, "fig_4_uncertainty")


def fig_turkiye(t4):
    sira = ["Önceki artçı ortalaması", "Doğrusal regresyon", "Random Forest", "XGBoost", "LightGBM", "Hibrit"]
    depremler = ["Kahramanmaraş 2023", "İzmit 1999", "Sisam–İzmir 2020"]
    d = t4[t4.yaklasim == YAK_B]
    renk = ["#BBBBBB", "#8C8C8C", "#7FA7D9", MAVI, "#1D4E89", TURUNCU]
    x = np.arange(len(depremler)); w = 0.13
    fig, ax = plt.subplots(figsize=(9.5, 4))
    for i, m in enumerate(sira):
        v = [d[(d.model == m) & (d.deprem == dep)].MAE.iloc[0] for dep in depremler]
        ax.bar(x + (i - 2.5) * w, v, w, color=renk[i], label=MODEL_EN[m])
    n = [int(d[(d.deprem == dep)].n.iloc[0]) for dep in depremler]
    ax.set_xticks(x); ax.set_xticklabels([f"{DEPREM_EN[dep]}\n({nn} aftershocks)" for dep, nn in zip(depremler, n)])
    ax.set_ylabel("Mean absolute error (MAE)"); ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 0.5)
    kaydet(fig, "fig_7_turkiye")


def fig_shap(egitim, y, katlar, ayar):
    # SHAP: demodaki son XGBoost (B) modeli, bütün eğitim artçıları (kod/merve_model/shap_son_model.py)
    gir = joblib.load(M.KOK / "modeller" / "en_iyi_model_B.joblib")["girdiler"]; X = egitim[~egitim.dizi_id.isin(["usp0009hev", "usp000j9rr"])][gir]  # son model Düzce ve Van hariç eğitildi
    sv = np.load(MK / "shap_degerleri_son_model.npy")
    assert sv.shape == X.shape, "shap_son_model.py yeniden çalıştırılmalı"
    on = pd.read_csv(MK / "shap_onem_son_model.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(on.girdi.map(GIRDI_EN), on.ortalama_abs_SHAP, color=[TURUNCU if g == "Dış faktör" else MAVI for g in on.grup])
    ax.set_xlabel("Mean |SHAP value| (magnitude units)")
    ax.legend(handles=[Patch(color=MAVI, label="Seismic feature"), Patch(color=TURUNCU, label="External factor")], frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    kaydet(fig, "fig_6a_shap_importance")
    shap.summary_plot(sv, X.rename(columns=GIRDI_EN), show=False, max_display=12, color_bar_label="Feature value")
    fig = plt.gcf(); fig.set_size_inches(9, 6.5)
    fig.axes[0].set_xlabel("SHAP value (effect on prediction, magnitude units)")
    kaydet(fig, "fig_6b_shap_summary")


def fig_test(t6):
    d = t6[t6.karsilastirma.str.contains("B − A")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    yy = np.arange(len(d))
    ax.errorbar(d.kat_fark_ort, yy, xerr=[d.kat_fark_ort - d.kat_GA_alt, d.kat_GA_ust - d.kat_fark_ort],
                fmt="o", color=MAVI, capsize=4, label="Across folds (corrected t-test, 95% confidence interval)")
    ax.errorbar(d.boot_fark, yy - 0.18, xerr=[d.boot_fark - d.boot_GA_alt, d.boot_GA_ust - d.boot_fark],
                fmt="s", color=TURUNCU, capsize=4, ms=4, label="Across sequences (bootstrap, 95% confidence interval)")
    ax.axvline(0, color="#333", lw=1, ls="--")
    ax.set_yticks(yy - 0.09)
    ax.set_yticklabels([MODEL_EN.get(s.split(":")[0].strip(), s.split(":")[0].strip()) for s in d.karsilastirma])
    ax.set_xlabel("MAE difference (B − A); negative values mean external factors reduce the error")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1); ax.grid(axis="x", alpha=0.3)
    kaydet(fig, "fig_5_external_factor_test")


def main():
    FK.mkdir(parents=True, exist_ok=True)
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))
    ms = pd.read_csv(M.TABLO / "model_sonuclari.csv")
    hb = pd.read_csv(M.TABLO / "hibrit_sonuclari.csv")
    hb = hb[hb.model.str.startswith("Hibrit")].assign(model="Hibrit")
    t2 = pd.concat([ms, hb], ignore_index=True)
    fig_workflow(); fig_dataset(df); fig_models(t2)
    fig_turkiye(pd.read_csv(MK / "turkiye_modeller.csv")); fig_test(pd.read_csv(MK / "istatistik_testleri.csv"))
    alt, _, ust = T.quantile_oof(egitim, y, katlar, ayar)
    fig_uncertainty(y, alt, ust)
    fig_shap(egitim, y, katlar, ayar)


if __name__ == "__main__":
    main()
