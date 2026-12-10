"""Makale için tablolar ve şekiller (Türkçe etiketli).

Önceki adımların çıktılarını (model_sonuclari, hibrit_sonuclari, sonuclar/makale/*.csv) okur. Kesin sayılar bu
dosyalardan gelir; burada yalnızca belirsizlik grafiği ve Türkçe SHAP grafikleri için gereken görülmemiş veri
tahminleri (5 katlı dizi bazlı bölme, Optuna ayarları) yeniden hesaplanır.

Bu betik demoya dokunmaz.
Çıktı : sonuclar/makale/sekiller/*.png (300 dpi; şekillerin içinde başlık yok, başlık makaledeki açıklamada)
        sonuclar/makale/makale_tablolari.xlsx (Tablo 1 – Tablo 7)
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\makale_sekil_tablo.py
"""
import json
import joblib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelleme as M

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold

MK = M.KOK / "sonuclar" / "makale"
SK = MK / "sekiller"
MAVI, TURUNCU, GRI, KIRMIZI = "#2F6DB5", "#D9822B", "#9A9A9A", "#C0392B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
YAK_B, YAK_A = "B (sismik + dış faktör)", "A (sismik)"
MODEL_TR = {"Önceki artçı ortalaması": "Basit yöntem", "Doğrusal regresyon": "Doğrusal regresyon",
            "Random Forest": "Random Forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Hibrit": "Hibrit"}


def kaydet(fig, ad):
    fig.savefig(SK / f"{ad}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Şekil:", ad)


def sekil_akis():
    adimlar = [("Veri toplama", "USGS ComCat · Ocak 1980–Haziran 2026\nM≥4,5 · 268.234 kayıt"),
               ("Ana deprem ve artçı ayrımı", "M≥6 ana deprem · Gardner–Knopoff mesafesi\n30 gün · en büyük ana deprem kuralı"),
               ("Girdilerin hesaplanması", "11 sismik girdi (sızıntısız)\n+ 6 dış faktör (Ay, gelgit, hava)"),
               ("Modelleme", "Basit yöntem · Doğrusal regresyon · Random Forest\nXGBoost · LightGBM · Hibrit · Optuna (iç içe doğrulama)"),
               ("Değerlendirme", "Dizi bazlı 5 katlı çapraz doğrulama · MAE, RMSE, R²\nKantil regresyon (PICP, MPIW) · SHAP · istatistiksel testler"),
               ("Bağımsız test", "Kahramanmaraş 2023 · İzmit 1999 · Sisam–İzmir 2020\n(eğitimden tamamen ayrı)")]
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
    kaydet(fig, "sekil_1_yontem_akisi")


def sekil_veri(art):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.hist(art.artci_buyukluk, bins=np.arange(4.45, 8.0, 0.1), color=MAVI, edgecolor="white")
    a1.set_yscale("log"); a1.set_xlabel("Artçı büyüklüğü (M)"); a1.set_ylabel("Artçı sayısı (logaritmik)")
    a1.set_title("(a) Artçı büyüklüklerinin dağılımı", loc="left", fontsize=10)
    saat = np.sort(art.zaman_farki_saat.clip(lower=0.01).to_numpy())
    oran = np.arange(1, len(saat) + 1) / len(saat) * 100
    a2.plot(saat, oran, color=MAVI, lw=2)
    for s_, et in [(24, "1 gün"), (168, "1 hafta")]:
        v = (saat <= s_).mean() * 100
        a2.plot([s_, s_], [0, v], color="#777", ls=":", lw=1); a2.plot(s_, v, "o", color=MAVI, ms=5)
        a2.text(s_ * 0.8, v + 3, f"{et}: %{v:.0f}", ha="right", fontsize=8.5)
    a2.set_xscale("log"); a2.set_xlabel("Ana depremden sonra geçen süre (logaritmik)"); a2.set_ylabel("Artçıların birikimli oranı (%)")
    a2.set_xticks([0.1, 1, 10, 100, 720]); a2.set_xticklabels(["6 dk", "1 sa", "10 sa", "100 sa", "30 gün"])
    a2.set_ylim(0, 102); a2.grid(alpha=0.3)
    a2.set_title("(b) Artçıların zamana göre birikimli dağılımı", loc="left", fontsize=10)
    fig.tight_layout(); kaydet(fig, "sekil_2_veri_seti")


def sekil_modeller(t2):
    sira = ["Önceki artçı ortalaması", "Doğrusal regresyon", "Random Forest", "XGBoost", "LightGBM", "Hibrit"]
    x = np.arange(len(sira)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for j, (yak, renk, et) in enumerate([(YAK_A, GRI, "A: sismik girdiler"), (YAK_B, MAVI, "B: sismik + dış faktörler")]):
        d = t2[t2.yaklasim == yak].set_index("model").reindex(sira)
        ax.bar(x + (j - 0.5) * w, d.MAE, w, yerr=d.MAE_std, capsize=3, color=renk, label=et, error_kw=dict(lw=0.9))
    ax.set_xticks(x); ax.set_xticklabels([MODEL_TR[s].replace(" ", "\n", 1) if s != "Hibrit" else "Hibrit\n(ortalama)" for s in sira])
    ax.set_ylim(0.24, 0.31); ax.set_ylabel("Ortalama mutlak hata (MAE)")
    ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", alpha=0.3)
    kaydet(fig, "sekil_3_model_karsilastirma")


def quantile_oof(egitim, y, katlar, ayar):
    X = egitim[M.YAKLASIMLAR[YAK_B]]
    alt, orta, ust = (np.zeros(len(y)) for _ in range(3))
    for k, (tr, te) in enumerate(katlar, 1):
        p = dict(ayar[YAK_B]["LightGBM"]["katlar"][k - 1])
        for dizi, q in [(alt, 0.05), (orta, 0.5), (ust, 0.95)]:
            dizi[te] = M.kur("LightGBM", {**p, "objective": "quantile", "alpha": q}).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    s = np.sort(np.vstack([alt, orta, ust]), axis=0)
    return s[0], s[1], s[2]


def sekil_belirsizlik(y, alt, ust):
    kumeler = [(4.5, 5.0, "4,5–5,0"), (5.0, 5.5, "5,0–5,5"), (5.5, 6.0, "5,5–6,0"), (6.0, 9.9, "≥6,0")]
    picp, n = [], []
    for a, b, _ in kumeler:
        m = (y >= a) & (y < b)
        picp.append(((y[m] >= alt[m]) & (y[m] <= ust[m])).mean() * 100); n.append(int(m.sum()))
    tr = pd.read_csv(MK / "quantile_turkiye_artcilar.csv")
    km = tr[(tr.yaklasim == YAK_B) & (tr.turkiye_vakasi == "Kahramanmaras_2023")].sort_values("zaman_farki_saat")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    xs = km.zaman_farki_saat.clip(lower=0.05)
    a1.fill_between(xs, km.alt, km.ust, color=MAVI, alpha=0.18, step="mid", label="%90 tahmin aralığı")
    a1.plot(xs, km.orta, "x", color=MAVI, ms=5, label="Ortanca tahmin")
    icinde = (km[M.HEDEF] >= km.alt) & (km[M.HEDEF] <= km.ust)
    a1.plot(xs[icinde], km[M.HEDEF][icinde], "o", color="#333", ms=4, label="Gerçek (aralıkta)")
    a1.plot(xs[~icinde], km[M.HEDEF][~icinde], "o", color=KIRMIZI, ms=5, label="Gerçek (aralık dışında)")
    a1.set_xscale("log"); a1.set_xticks([0.1, 1, 10, 100, 720]); a1.set_xticklabels(["6 dk", "1 sa", "10 sa", "100 sa", "30 gün"])
    a1.set_xlabel("Ana depremden sonra geçen süre"); a1.set_ylabel("Artçı büyüklüğü (M)")
    a1.set_title("(a) Kahramanmaraş 2023: tahmin aralıkları", loc="left", fontsize=10); a1.legend(frameon=False, fontsize=8)
    bar = a2.bar([k[2] for k in kumeler], picp, color=[MAVI, MAVI, TURUNCU, KIRMIZI])
    a2.axhline(90, color="#333", ls="--", lw=1); a2.text(3.45, 91.5, "hedef %90", ha="right", fontsize=8)
    for b, v, nn in zip(bar, picp, n):
        a2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"%{v:.0f}\n(n={nn:,})".replace(",", "."), ha="center", fontsize=8)
    a2.set_ylim(0, 112); a2.set_xlabel("Gerçek artçı büyüklüğü"); a2.set_ylabel("Aralığa düşme oranı, PICP (%)")
    a2.set_title("(b) Büyüklük sınıfına göre PICP (çapraz doğrulama)", loc="left", fontsize=10)
    fig.tight_layout(); kaydet(fig, "sekil_4_belirsizlik")
    return pd.DataFrame({"Büyüklük sınıfı": [k[2] for k in kumeler], "Artçı sayısı": n, "PICP (%)": np.round(picp, 1)})


def sekil_turkiye(t4):
    sira = ["Önceki artçı ortalaması", "Doğrusal regresyon", "Random Forest", "XGBoost", "LightGBM", "Hibrit"]
    depremler = ["Kahramanmaraş 2023", "İzmit 1999", "Sisam–İzmir 2020"]
    d = t4[t4.yaklasim == YAK_B]
    renk = ["#BBBBBB", "#8C8C8C", "#7FA7D9", MAVI, "#1D4E89", TURUNCU]
    x = np.arange(len(depremler)); w = 0.13
    fig, ax = plt.subplots(figsize=(9.5, 4))
    for i, m in enumerate(sira):
        v = [d[(d.model == m) & (d.deprem == dep)].MAE.iloc[0] for dep in depremler]
        ax.bar(x + (i - 2.5) * w, v, w, color=renk[i], label=MODEL_TR[m])
    n = [int(d[(d.deprem == dep)].n.iloc[0]) for dep in depremler]
    ax.set_xticks(x); ax.set_xticklabels([f"{dep}\n({nn} artçı)" for dep, nn in zip(depremler, n)])
    ax.set_ylabel("Ortalama mutlak hata (MAE)"); ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 0.5)
    kaydet(fig, "sekil_5_turkiye")


def sekil_shap(egitim, y, katlar, ayar):
    # SHAP: demodaki son XGBoost (B) modeli, bütün eğitim artçıları (kod/merve_model/shap_son_model.py)
    gir = joblib.load(M.KOK / "modeller" / "en_iyi_model_B.joblib")["girdiler"]; X = egitim[~egitim.dizi_id.isin(["usp0009hev", "usp000j9rr"])][gir]  # son model Düzce ve Van hariç eğitildi
    sv = np.load(MK / "shap_degerleri_son_model.npy")
    assert sv.shape == X.shape, "shap_son_model.py yeniden çalıştırılmalı"
    on = pd.read_csv(MK / "shap_onem_son_model.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(on.aciklama, on.ortalama_abs_SHAP, color=[TURUNCU if g == "Dış faktör" else MAVI for g in on.grup])
    ax.set_xlabel("Ortalama |SHAP değeri| (büyüklük birimi)")
    ax.legend(handles=[Patch(color=MAVI, label="Sismik girdi"), Patch(color=TURUNCU, label="Dış faktör")], frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    kaydet(fig, "sekil_6a_shap_onem")
    shap.summary_plot(sv, X.rename(columns=M.ACIKLAMA), show=False, max_display=12, color_bar_label="Girdi değeri")
    fig = plt.gcf(); fig.set_size_inches(9, 6.5)
    fig.axes[0].set_xlabel("SHAP değeri (tahmine etkisi, büyüklük birimi)")
    cb = fig.axes[-1]
    cb.set_yticklabels(["Düşük", "Yüksek"]) if len(cb.get_yticklabels()) == 2 else None
    kaydet(fig, "sekil_6b_shap_ozet")


def sekil_test(t6):
    d = t6[t6.karsilastirma.str.contains("B − A")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    yy = np.arange(len(d))
    ax.errorbar(d.kat_fark_ort, yy, xerr=[d.kat_fark_ort - d.kat_GA_alt, d.kat_GA_ust - d.kat_fark_ort],
                fmt="o", color=MAVI, capsize=4, label="Katlar üzerinden (düzeltilmiş t-testi, %95 güven aralığı)")
    ax.errorbar(d.boot_fark, yy - 0.18, xerr=[d.boot_fark - d.boot_GA_alt, d.boot_GA_ust - d.boot_fark],
                fmt="s", color=TURUNCU, capsize=4, ms=4, label="Diziler üzerinden (önyükleme, %95 güven aralığı)")
    ax.axvline(0, color="#333", lw=1, ls="--")
    ax.set_yticks(yy - 0.09); ax.set_yticklabels([s.split(":")[0] for s in d.karsilastirma])
    ax.set_xlabel("MAE farkı (B − A); sıfırdan küçükse dış faktörler hatayı azaltır")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1); ax.grid(axis="x", alpha=0.3)
    kaydet(fig, "sekil_7_dis_faktor_testi")


def main():
    SK.mkdir(parents=True, exist_ok=True)
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))

    ms = pd.read_csv(M.TABLO / "model_sonuclari.csv")
    hb = pd.read_csv(M.TABLO / "hibrit_sonuclari.csv")
    hb = hb[hb.model.str.startswith("Hibrit")].assign(model="Hibrit")
    t2 = pd.concat([ms, hb], ignore_index=True)
    t4 = pd.read_csv(MK / "turkiye_modeller.csv")
    t6 = pd.read_csv(MK / "istatistik_testleri.csv")
    ana = pd.read_csv(M.KOK / "veri" / "islenmis" / "ana_depremler.csv")

    sekil_akis(); sekil_veri(df); sekil_modeller(t2); sekil_turkiye(t4); sekil_test(t6)
    alt, _, ust = quantile_oof(egitim, y, katlar, ayar)
    t3b = sekil_belirsizlik(y, alt, ust)
    sekil_shap(egitim, y, katlar, ayar)

    # ---------------- Tablolar
    tab1 = pd.DataFrame([
        ["Kaynak", "USGS ANSS Kapsamlı Deprem Kataloğu (ComCat)"],
        ["Dönem", "1 Ocak 1980 – 30 Haziran 2026, dünya geneli"],
        ["Ham kayıt (M≥4,5)", "268.234"],
        ["Ana deprem eşiği", "M≥6,0 (en geç 31 Mayıs 2026)"],
        ["Bulunan ana deprem", f"{len(ana):,}".replace(",", ".")],
        ["Artçısı olan dizi", f"{(ana.artci_sayisi > 0).sum():,}".replace(",", ".")],
        ["Artçı sayısı", f"{len(df):,}".replace(",", ".")],
        ["Eğitim ve doğrulama", f"{len(egitim):,} artçı / {egitim.dizi_id.nunique():,} dizi".replace(",", ".")],
        ["Bağımsız test (Türkiye)", "Kahramanmaraş 2023 (55), İzmit 1999 (23), Sisam–İzmir 2020 (6) artçı"],
        ["Hedef değişken", f"Artçı büyüklüğü: ortalama {egitim.artci_buyukluk.mean():.2f}, standart sapma {egitim.artci_buyukluk.std():.2f}, "
                           f"en küçük {egitim.artci_buyukluk.min():.1f}, en büyük {egitim.artci_buyukluk.max():.1f}".replace(".", ",")],
        ["M≥6 artçı oranı", f"%{(egitim.artci_buyukluk >= 6).mean() * 100:.1f}".replace(".", ",")],
    ], columns=["Özellik", "Değer"])

    tab2 = t2[["yaklasim", "model", "MAE", "MAE_std", "RMSE", "R2", "taban_gore_MAE_iyilesme_%"]].copy()
    tab2["model"] = tab2.model.map(lambda m: "Hibrit (RF + XGBoost + LightGBM ortalaması)" if m == "Hibrit" else MODEL_TR.get(m, m))
    tab2.columns = ["Yaklaşım", "Model", "MAE", "MAE standart sapması", "RMSE", "R²", "Basit yönteme göre iyileşme (%)"]
    tab2 = tab2.round({"MAE": 4, "MAE standart sapması": 4, "RMSE": 4, "R²": 3, "Basit yönteme göre iyileşme (%)": 1})

    qo = pd.read_csv(MK / "quantile_ozet.csv"); qt = pd.read_csv(MK / "quantile_turkiye.csv")
    tab3 = pd.concat([qo.assign(deprem="Çapraz doğrulama (5 kat)")[["yaklasim", "deprem", "PICP", "MPIW", "MAE", "RMSE", "PICP_M6"]],
                      qt[["yaklasim", "deprem", "PICP", "MPIW", "MAE", "RMSE", "PICP_M6"]].assign(
                          deprem=lambda d: d.deprem.map({"Izmit_1999": "İzmit 1999", "Kahramanmaras_2023": "Kahramanmaraş 2023",
                                                         "Sisam_Izmir_2020": "Sisam–İzmir 2020"}))], ignore_index=True)
    tab3.columns = ["Yaklaşım", "Değerlendirme", "PICP", "MPIW", "MAE (ortanca)", "RMSE (ortanca)", "PICP (M≥6)"]
    tab3 = tab3.round(3)

    tab4 = t4.pivot_table(index=["yaklasim", "model"], columns="deprem", values="MAE").reset_index()
    tab4["model"] = tab4.model.map(MODEL_TR)
    tab4 = tab4[["yaklasim", "model", "Kahramanmaraş 2023", "İzmit 1999", "Sisam–İzmir 2020", "Üç deprem birlikte"]].round(3)
    tab4.columns = ["Yaklaşım", "Model", "Kahramanmaraş 2023", "İzmit 1999", "Sisam–İzmir 2020", "Üç deprem birlikte"]

    sh = pd.read_csv(MK / "shap_onem_son_model.csv")
    perm = pd.read_csv(M.TABLO / "oznitelik_onemi.csv")[["girdi", "onem_%"]]
    tab5 = sh.merge(perm, on="girdi")[["shap_sira", "aciklama", "grup", "pay_%", "permutasyon_sira", "onem_%"]].round(2)
    tab5.columns = ["SHAP sırası", "Girdi", "Grup", "SHAP payı (%)", "Permütasyon sırası", "Permütasyon payı (%)"]

    tab6 = t6[["karsilastirma", "MAE_1", "MAE_2", "kat_fark_ort", "kat_GA_alt", "kat_GA_ust", "p_ttest_duzeltilmis",
               "kat_iyi_sayisi", "boot_GA_alt", "boot_GA_ust", "p_wilcoxon_dizi"]].copy()
    tab6.columns = ["Karşılaştırma", "MAE (1)", "MAE (2)", "Fark (kat ort.)", "%95 GA alt (kat)", "%95 GA üst (kat)",
                    "p (düzeltilmiş t)", "1'in daha iyi olduğu kat (5 içinde)", "%95 GA alt (dizi önyükleme)",
                    "%95 GA üst (dizi önyükleme)", "p (Wilcoxon, dizi)"]
    tab6 = tab6.round(5)

    j = json.loads((M.TABLO / "optuna_ayarlar.json").read_text(encoding="utf-8"))
    uzay = {"LightGBM": "n_estimators 200–1.500; learning_rate 0,01–0,2; num_leaves 8–128; min_child_samples 10–200; "
                        "subsample 0,5–1; colsample_bytree 0,5–1; reg_lambda 0,001–10 (40 deneme)",
            "XGBoost": "n_estimators 200–1.500; learning_rate 0,01–0,2; max_depth 3–10; min_child_weight 1–50; "
                       "subsample 0,5–1; colsample_bytree 0,5–1; reg_lambda 0,001–10 (40 deneme)",
            "Random Forest": "300 ağaç; min_samples_leaf 1–50; max_features 0,2–1; max_depth 6–40 (20 deneme)"}
    tab7 = pd.DataFrame([[yak, mod, uzay[mod], ", ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in j[yak][mod]["son"].items())]
                         for yak in j for mod in j[yak]], columns=["Yaklaşım", "Model", "Arama aralığı", "Seçilen ayar (son model)"])

    with pd.ExcelWriter(MK / "makale_tablolari.xlsx") as xw:
        # sayfa adları makaledeki tablo numaralarıyla aynı (Tablo 2 = girdi listesi, metinde)
        for ad, t in [("Tablo1_Veri", tab1), ("Tablo3_Optuna", tab7), ("Tablo4_Modeller", tab2),
                      ("Tablo5_PICP_buyukluk", t3b), ("Tablo6_Belirsizlik", tab3), ("Tablo7_Istatistik", tab6),
                      ("Tablo8_SHAP", tab5), ("Tablo9_Turkiye", tab4)]:
            t.to_excel(xw, sheet_name=ad, index=False)
    print("\nTablo 3b (PICP, büyüklük sınıfına göre):\n" + t3b.to_string(index=False))
    print("Kaydedildi:", MK / "makale_tablolari.xlsx")


if __name__ == "__main__":
    main()
