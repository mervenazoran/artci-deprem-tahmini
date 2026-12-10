"""Hakem ön incelemesi (10 Aralık 2026) – Sabit ortanca karşılaştırması.

MAE için en iyi sabit tahmin, eğitim verisinin ortancasıdır. Bu betik, her artçıya eğitim katının ortancasını
(bütün katlarda 4,8) veren "sabit ortanca" tahmini ile ana deneydeki modelleri aynı 5 katlı dizi bazlı bölmede
karşılaştırır. Ayrıca LightGBM kantil regresyonunun ortanca (q = 0,5) modelinin görülmemiş veri tahminlerini üretir.

Not: Gutenberg–Richter beklenen değeri (Aki b-değeri, yarım aralık düzeltmesi) cebirsel olarak eğitim ortalamasına
eşittir: b = log10(e) / (ort − 4,45) ise 4,45 + 1 / (b ln 10) = ort.

Mevcut sonuç dosyalarına, modellere ve demoya dokunmaz. Çıktılar sonuclar/duyarlilik/sabit_ortanca_*.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\sabit_ortanca.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import duyarlilik_analizi as D
import istatistik_testi as IT
import modelleme as M
import quantile_model as Q

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

C = D.CIKTI
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
pd.set_option("display.width", 300)


def sabit(y, katlar, f=np.median):
    t = np.full(len(y), np.nan)
    for tr, te in katlar:
        t[te] = f(y[tr])
    return t


def main():
    ayar, egitim, _, y, g, katlar = D.yukle()
    o = D.oof_oku()
    assert np.allclose(o.y.to_numpy(), y)
    ort_sabit = sabit(y, katlar)
    print("Katların eğitim ortancaları:", [float(np.median(y[tr])) for tr, _ in katlar])
    gr = sabit(y, katlar, np.mean)

    # ---- kantil ortanca modeli (q = 0,5), A ve B, görülmemiş veri tahminleri
    q50 = {}
    for yak, girdiler in M.YAKLASIMLAR.items():
        t = np.full(len(y), np.nan)
        for k, (tr, te) in enumerate(katlar, 1):
            p = Q.lgbm_ayar(ayar, yak, k)
            m = M.kur("LightGBM", {**p, "objective": "quantile", "alpha": 0.5}).fit(egitim[girdiler].iloc[tr], y[tr])
            t[te] = m.predict(egitim[girdiler].iloc[te])
        q50[yak[0]] = t
        print(yak, "kantil ortanca MAE (kat ort.):", np.mean([mae(t[te], y[te]) for _, te in katlar]))

    # ---- Tablo 4 satırları
    tah = {"Sabit ortanca": ort_sabit, "G–R beklenen değeri (= eğitim ortalaması)": gr,
           "Basit yöntem": o["A|Önceki artçı ortalaması"].to_numpy(),
           "A|XGBoost": o["A|XGBoost"].to_numpy(), "B|XGBoost": o["B|XGBoost"].to_numpy(),
           "A|LightGBM": o["A|LightGBM"].to_numpy(), "B|LightGBM": o["B|LightGBM"].to_numpy(),
           "A|Kantil ortanca": q50["A"], "B|Kantil ortanca": q50["B"]}
    s = []
    for ad, t in tah.items():
        ol = [M.olc(y[te], t[te]) for _, te in katlar]
        s.append(dict(model=ad, MAE=np.mean([x["MAE"] for x in ol]), MAE_std=np.std([x["MAE"] for x in ol], ddof=1),
                      RMSE=np.mean([x["RMSE"] for x in ol]), R2=np.mean([x["R2"] for x in ol])))
    s = pd.DataFrame(s)
    s["basit_gore_%"] = (0.30362 - s.MAE) / 0.30362 * 100
    taban = s.loc[s.model == "Sabit ortanca", "MAE"].iloc[0]
    s["ortanca_gore_%"] = (taban - s.MAE) / taban * 100
    print(s.round(5).to_string(index=False))
    s.to_csv(C / "sabit_ortanca_tablo4.csv", index=False, encoding="utf-8-sig", float_format="%.5f")

    # ---- Tablo 5: büyüklük sınıflarına göre
    xb = tah["B|XGBoost"]
    sat = []
    for a, b, ad in D.SINIFLAR + [(0, 99, "Hepsi")]:
        m = (y >= a) & (y < b)
        sat.append(dict(sinif=ad, n=int(m.sum()), MAE_XGB_B=mae(xb[m], y[m]), MAE_sabit=mae(ort_sabit[m], y[m]),
                        MAE_kantil_B=mae(q50["B"][m], y[m]), MAE_basit=mae(tah["Basit yöntem"][m], y[m]),
                        sapma_sabit=float(np.mean(ort_sabit[m] - y[m]))))
    grup = np.where(o.magType == "mb", "mb", np.where(o.magType.isin(D.MW_TURLERI), "Mw", "diğer"))
    for gr_ in ["mb", "Mw"]:
        m = grup == gr_
        sat.append(dict(sinif=f"tür {gr_}", n=int(m.sum()), MAE_XGB_B=mae(xb[m], y[m]), MAE_sabit=mae(ort_sabit[m], y[m]),
                        MAE_kantil_B=mae(q50["B"][m], y[m]), MAE_basit=mae(tah["Basit yöntem"][m], y[m]),
                        sapma_sabit=float(np.mean(ort_sabit[m] - y[m])), ort_buyukluk=float(y[m].mean()),
                        M6_orani=float((y[m] >= 6).mean())))
    # her dizinin en büyük artçısı
    d = pd.DataFrame(dict(g=g, y=y, s=ort_sabit))
    eb = d.loc[d.groupby("g").y.idxmax()]
    sat.append(dict(sinif="dizinin en büyük artçısı", n=len(eb), MAE_sabit=mae(eb.s, eb.y), sapma_sabit=float(np.mean(eb.s - eb.y))))
    sn = pd.DataFrame(sat)
    print(sn.round(3).to_string(index=False))
    sn.to_csv(C / "sabit_ortanca_siniflar.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # ---- Tablo 7: istatistik (önceki dokuz karşılaştırma + iki yeni), Holm 11 karşılaştırma üzerinden
    p_c = D.cv_modeller(egitim, y, katlar, D.OLAY_ONCESI, ayar)
    h = lambda t: np.abs(np.asarray(t) - y)
    H = {c: h(o[c]) for c in o.columns if "|" in c}
    H["C|XGBoost"] = h(p_c["XGBoost"]); H["GR"] = h(gr); H["SO"] = h(ort_sabit); H["Q|B"] = h(q50["B"])
    kars = [(f"{a}: B − A", f"B|{a}", f"A|{a}") for a in D.UCLU + ["Hibrit"]] + [
        ("XGBoost (B) − basit yöntem", "B|XGBoost", "A|Önceki artçı ortalaması"),
        ("Hibrit (B) − XGBoost (B)", "B|Hibrit", "B|XGBoost"),
        ("XGBoost (B) − G–R beklenen değeri", "B|XGBoost", "GR"),
        ("XGBoost (C) − basit yöntem", "C|XGBoost", "A|Önceki artçı ortalaması"),
        ("XGBoost (C) − XGBoost (A)", "C|XGBoost", "A|XGBoost"),
        ("XGBoost (B) − sabit ortanca", "B|XGBoost", "SO"),
        ("Kantil ortanca (B) − sabit ortanca", "Q|B", "SO")]
    kod, idx = np.unique(g, return_inverse=True); n = np.bincount(idx)
    rng = np.random.default_rng(M.TOHUM)
    r = []
    for ad, a, b in kars:
        dd = np.bincount(idx, weights=H[a]) / n - np.bincount(idx, weights=H[b]) / n
        dz = dd[dd != 0]; rk = stats.rankdata(np.abs(dz))
        r.append(dict(karsilastirma=ad, **IT.kat_testi(H[a], H[b], katlar), **IT.dizi_testi(H[a], H[b], g, rng),
                      goreli_yuzde=(H[a].mean() - H[b].mean()) / H[b].mean() * 100,
                      r_rb=(rk[dz > 0].sum() - rk[dz < 0].sum()) / rk.sum(),
                      dizi_kotu=int((dd > 0).sum()), dizi_iyi=int((dd < 0).sum()), dizi_sifir=int((dd == 0).sum()),
                      dizi_ortanca_fark=float(np.median(dd))))
    r = pd.DataFrame(r)
    r["p_t_holm"] = D.holm(r.p_ttest_duzeltilmis); r["p_w_holm"] = D.holm(r.p_wilcoxon_dizi)
    print(r[["karsilastirma", "kat_fark_ort", "kat_GA_alt", "kat_GA_ust", "p_ttest_duzeltilmis", "p_t_holm",
             "kat_iyi_sayisi", "boot_GA_alt", "boot_GA_ust", "p_wilcoxon_dizi", "p_w_holm", "goreli_yuzde", "r_rb",
             "dizi_kotu", "dizi_iyi", "dizi_sifir", "dizi_ortanca_fark"]].to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    r.to_csv(C / "sabit_ortanca_tablo7.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    # ---- Tablo 9: Türkiye (beş dizi çıkarılarak eğitilen düzen)
    df = pd.read_csv(M.VERI, low_memory=False)
    import turkiye_bes_dizi as T
    df["vaka"] = df["turkiye_vakasi"].fillna(df["dizi_id"].map(T.EK))
    ytr = df.loc[df.vaka.isna(), M.HEDEF].to_numpy()
    med5 = float(np.median(ytr))
    art = pd.read_csv(C / "turkiye_bes_dizi_artcilar.csv")
    tsat = []
    for gir in ["A", "B", "Olay öncesi"]:
        a = art[art.girdiler == gir]
        for v in T.SIRA:
            d = a if v == "Hepsi" else a[a.vaka == v]
            tsat.append(dict(girdiler=gir, deprem=v, n=len(d), sabit_ortanca=mae(med5, d[M.HEDEF]),
                             XGBoost=mae(d.XGBoost, d[M.HEDEF]), kantil_ortanca=mae(d.orta, d[M.HEDEF])))
    ts = pd.DataFrame(tsat)
    print("Beş dizi çıkarılmış eğitim verisinin ortancası:", med5, "n =", len(ytr))
    print(ts.round(3).to_string(index=False))
    ts.to_csv(C / "sabit_ortanca_turkiye.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # ---- Tablo 10: duyarlılık analizleri
    dsat = [dict(analiz="Ana deney", n=len(y), sabit=np.mean([mae(ort_sabit[te], y[te]) for _, te in katlar]),
                 XGB=np.mean([mae(o["A|XGBoost"].to_numpy()[te], y[te]) for _, te in katlar]))]
    alt = pd.read_csv(C / "tur_alt_kume_cv.csv")
    for gr_ in ["mb", "Mw"]:
        mk = grup == gr_
        v = [mae(np.median(y[tr[mk[tr]]]), y[te[mk[te]]]) for tr, te in katlar]
        xg = alt[(alt.alt_kume == gr_) & (alt.model == "XGBoost")].MAE.iloc[0]
        dsat.append(dict(analiz=f"yalnız {gr_}", n=int(mk.sum()), sabit=np.mean(v), XGB=xg,
                         ortancalar=str([float(np.median(y[tr[mk[tr]]])) for tr, _ in katlar])))
    gka = pd.read_csv(C / "gk_artcilar.csv", low_memory=False)
    ge = gka[gka.turkiye_vakasi.isna() | (gka.turkiye_vakasi == "")].reset_index(drop=True)
    yg, gg = ge[M.HEDEF].to_numpy(), ge["dizi_id"].to_numpy()
    kg = list(GroupKFold(n_splits=M.KAT).split(ge, yg, gg))
    gcv = pd.read_csv(C / "gk_cv.csv")
    m30 = ge.zaman_farki_saat.to_numpy() <= 30 * 24
    dsat.append(dict(analiz="GK özgün pencere", n=len(yg), sabit=np.mean([mae(np.median(yg[tr]), yg[te]) for tr, te in kg]),
                     XGB=gcv[(gcv.girdiler == "A") & (gcv.model == "XGBoost")].MAE.iloc[0],
                     ortancalar=str([float(np.median(yg[tr])) for tr, _ in kg])))
    dsat.append(dict(analiz="GK ilk 30 gün", n=int(m30.sum()),
                     sabit=np.mean([mae(np.median(yg[tr]), yg[te[m30[te]]]) for tr, te in kg]),
                     XGB=gcv[(gcv.girdiler == "A, yalnız ilk 30 gün") & (gcv.model == "XGBoost")].MAE.iloc[0]))
    el = pd.read_csv(C / "elbistan_bagimsiz_artcilar.csv")
    med_tum = float(np.median(y))
    for dz, d in el.groupby("dizi", sort=False):
        dsat.append(dict(analiz=f"Elbistan bağımsız: {dz}", n=len(d), sabit=mae(med_tum, d.mag), XGB=mae(d.XGB_A, d.mag)))
    ds = pd.DataFrame(dsat)
    ds["XGB_sabite_gore_%"] = (ds.sabit - ds.XGB) / ds.sabit * 100
    print(ds.round(4).to_string(index=False))
    ds.to_csv(C / "sabit_ortanca_duyarlilik.csv", index=False, encoding="utf-8-sig", float_format="%.4f")


if __name__ == "__main__":
    main()
