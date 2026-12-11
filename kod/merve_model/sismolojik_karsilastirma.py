"""Danışman ikinci incelemesi (11 Aralık 2026) – Sismolojik karşılaştırma yöntemleri.

Ana deneydeki karşılaştırmalara iki sismolojik yöntem eklenir. İkisi de artçı büyüklüklerinin Gutenberg–Richter (G–R)
dağılımına uyduğunu varsayar (Reasenberg ve Jones, 1989 modelinin büyüklük kısmı). Tamamlılık büyüklüğü Mc = 4,5 ve
katalogdaki 0,1'lik aralık için yarım aralık düzeltmesiyle dağılımın alt sınırı M0 = 4,45 alınmıştır.
G–R dağılımında beklenen değer M0 + 1/(b ln10), ortanca M0 + log10(2)/b'dir.

1) Reasenberg–Jones genel parametreleri: b = 0,91 (Reasenberg ve Jones, 1989; genel Kaliforniya dizisi).
   Her artçıya aynı değer verilir (ortanca ve beklenen değer).
2) Diziye özgü (Bayesçi) G–R: b-değeri dizinin o ana kadarki artçılarından Aki (1965) yöntemiyle hesaplanır, ancak
   az artçılı dizilerde kararsız olmaması için eğitim verisinin b-değerine doğru çekilir:
       m_k = (n · önceki_ortalama + k · eğitim_ortalaması) / (n + k),  b = log10(e) / (m_k − M0)
   n önceki artçı sayısıdır. k (çekme gücü) her dış katta yalnız o katın eğitim kısmında, iç 5 katlı dizi bazlı
   doğrulamayla seçilir. k → 0 iken beklenen değer basit yönteme (önceki artçıların ortalaması), k → ∞ iken eğitim
   ortalamasına eşit olur. Not: Aki tahmincisiyle diziye özgü G–R beklenen değeri cebirsel olarak önceki artçıların
   ortalamasına, yani basit yönteme eşittir.

Mevcut sonuç dosyalarına, modellere ve demoya dokunmaz. Çıktılar sonuclar/duyarlilik/sismolojik_*.csv
Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\sismolojik_karsilastirma.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import duyarlilik_analizi as D
import istatistik_testi as IT
import modelleme as M

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

C = D.CIKTI
M0 = 4.45
B_RJ = 0.91
LOG2 = np.log10(2.0)
K_IZGARA = [0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 100, 200, 500, 1e9]
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def gr(m_ort, tur):
    """Ortalaması m_ort olan G–R dağılımının beklenen değeri ya da ortancası (Aki b-değeri)."""
    return m_ort if tur == "beklenen" else M0 + np.log(2.0) * (m_ort - M0)


def bayes_tahmin(n, onceki, egitim_ort, k, tur):
    n = np.nan_to_num(np.asarray(n, float)); onceki = np.nan_to_num(np.asarray(onceki, float))
    m_k = (n * onceki + k * egitim_ort) / (n + k) if k > 0 else np.where(n > 0, onceki, egitim_ort)
    m_k = np.where(n + k > 0, m_k, egitim_ort)
    return gr(m_k, tur)


def k_sec(d, y, g, tur):
    """Eğitim kısmında iç 5 katlı dizi bazlı doğrulamayla k seçer."""
    ic = list(GroupKFold(n_splits=M.KAT).split(d, y, g))
    hata = []
    for k in K_IZGARA:
        h = [mae(bayes_tahmin(d.onceki_sayi.values[te], d.onceki_ort.values[te], y[tr].mean(), k, tur), y[te])
             for tr, te in ic]
        hata.append(np.mean(h))
    return K_IZGARA[int(np.argmin(hata))]


def main():
    ayar, egitim, _, y, g, katlar = D.yukle()
    o = D.oof_oku()
    assert np.allclose(o.y.to_numpy(), y)

    rj = {t: (M0 + 1 / (B_RJ * np.log(10)) if t == "beklenen" else M0 + LOG2 / B_RJ) for t in ("beklenen", "ortanca")}
    print("R–J (b = 0,91) beklenen değer: %.4f, ortanca: %.4f" % (rj["beklenen"], rj["ortanca"]))

    tah, secilen = {}, []
    for tur in ("ortanca", "beklenen"):
        tah[f"RJ_{tur}"] = np.full(len(y), rj[tur])
        t = np.full(len(y), np.nan)
        for kat, (tr, te) in enumerate(katlar, 1):
            d_tr = egitim.iloc[tr]
            k = k_sec(d_tr, y[tr], g[tr], tur)
            m_tr = y[tr].mean()
            secilen.append(dict(tur=tur, kat=kat, k=k, egitim_ort=m_tr, b_egitim=np.log10(np.e) / (m_tr - M0)))
            t[te] = bayes_tahmin(egitim.onceki_sayi.values[te], egitim.onceki_ort.values[te], m_tr, k, tur)
        tah[f"Bayes_{tur}"] = t
    sec = pd.DataFrame(secilen)
    print(sec.to_string(index=False))

    sabit = np.full(len(y), np.nan)
    for tr, te in katlar:
        sabit[te] = np.median(y[tr])
    tum = {"Basit yöntem": o["A|Önceki artçı ortalaması"].to_numpy(), "Sabit ortanca": sabit,
           "R–J b=0,91 ortanca": tah["RJ_ortanca"], "R–J b=0,91 beklenen değer": tah["RJ_beklenen"],
           "Diziye özgü G–R ortanca": tah["Bayes_ortanca"], "Diziye özgü G–R beklenen değer": tah["Bayes_beklenen"],
           "XGBoost (B)": o["B|XGBoost"].to_numpy()}

    # ---- genel sonuçlar
    s = []
    for ad, t in tum.items():
        ol = [M.olc(y[te], t[te]) for _, te in katlar]
        s.append(dict(model=ad, MAE=np.mean([x["MAE"] for x in ol]), MAE_std=np.std([x["MAE"] for x in ol], ddof=1),
                      RMSE=np.mean([x["RMSE"] for x in ol]), R2=np.mean([x["R2"] for x in ol])))
    s = pd.DataFrame(s)
    s["basit_gore_%"] = (s.loc[s.model == "Basit yöntem", "MAE"].iloc[0] - s.MAE) / s.loc[s.model == "Basit yöntem", "MAE"].iloc[0] * 100
    s["XGB_bunun_gore_%"] = (s.MAE - s.loc[s.model == "XGBoost (B)", "MAE"].iloc[0]) / s.MAE * 100
    print(s.round(4).to_string(index=False))
    s.to_csv(C / "sismolojik_cv.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    sec.to_csv(C / "sismolojik_k_secimi.csv", index=False, encoding="utf-8-sig", float_format="%.5f")

    # ---- büyüklük sınıfları ve dizinin en büyük artçısı
    sat = []
    for a, b, ad in D.SINIFLAR + [(0, 99, "Hepsi")]:
        m = (y >= a) & (y < b)
        r = dict(sinif=ad, n=int(m.sum()))
        for k_, t in tum.items():
            r[f"MAE|{k_}"] = mae(t[m], y[m]); r[f"sapma|{k_}"] = float(np.mean(t[m] - y[m]))
        sat.append(r)
    d = pd.DataFrame(dict(g=g, y=y, **{k_: v for k_, v in tum.items()}))
    eb = d.loc[d.groupby("g").y.idxmax()]
    r = dict(sinif="dizinin en büyük artçısı", n=len(eb))
    for k_ in tum:
        r[f"MAE|{k_}"] = mae(eb[k_], eb.y); r[f"sapma|{k_}"] = float(np.mean(eb[k_] - eb.y))
    sat.append(r)
    sn = pd.DataFrame(sat)
    print(sn.T.to_string())
    sn.to_csv(C / "sismolojik_siniflar.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # ---- istatistik: XGBoost (B) − her yeni yöntem (Holm, bu dört karşılaştırma içinde)
    rng = np.random.default_rng(M.TOHUM)
    hx = np.abs(tum["XGBoost (B)"] - y)
    rs = []
    for ad in ["R–J b=0,91 ortanca", "R–J b=0,91 beklenen değer", "Diziye özgü G–R ortanca", "Diziye özgü G–R beklenen değer"]:
        hb = np.abs(tum[ad] - y)
        kod, idx = np.unique(g, return_inverse=True); n = np.bincount(idx)
        dd = np.bincount(idx, weights=hx) / n - np.bincount(idx, weights=hb) / n
        rs.append(dict(karsilastirma=f"XGBoost (B) − {ad}", **IT.kat_testi(hx, hb, katlar), **IT.dizi_testi(hx, hb, g, rng),
                       dizi_kotu=int((dd > 0).sum()), dizi_iyi=int((dd < 0).sum())))
    rs = pd.DataFrame(rs)
    rs["p_t_holm"] = D.holm(rs.p_ttest_duzeltilmis); rs["p_w_holm"] = D.holm(rs.p_wilcoxon_dizi)
    print(rs.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    rs.to_csv(C / "sismolojik_testler.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    # ---- Türkiye: beş dizi çıkarılarak eğitilen düzen
    import turkiye_bes_dizi as T
    df = pd.read_csv(M.VERI, low_memory=False)
    df["vaka"] = df["turkiye_vakasi"].fillna(df["dizi_id"].map(T.EK))
    tr_d = df[df.vaka.isna()].reset_index(drop=True)
    ytr, gtr = tr_d[M.HEDEF].to_numpy(), tr_d["dizi_id"].to_numpy()
    te_d = df[df.vaka.notna()].reset_index(drop=True)
    yte = te_d[M.HEDEF].to_numpy()
    m_tr = ytr.mean()
    ttah = {"Sabit ortanca": np.full(len(yte), np.median(ytr)),
            "R–J b=0,91 ortanca": np.full(len(yte), rj["ortanca"]),
            "R–J b=0,91 beklenen değer": np.full(len(yte), rj["beklenen"]),
            "Basit yöntem": te_d.onceki_ort.fillna(m_tr).to_numpy()}
    for tur in ("ortanca", "beklenen"):
        k = k_sec(tr_d, ytr, gtr, tur)
        print("Türkiye eğitimi için seçilen k (%s): %s" % (tur, k))
        ttah[f"Diziye özgü G–R {'ortanca' if tur == 'ortanca' else 'beklenen değer'}"] = bayes_tahmin(
            te_d.onceki_sayi.values, te_d.onceki_ort.values, m_tr, k, tur)
    xgb = pd.read_csv(C / "turkiye_bes_dizi_artcilar.csv")
    xgb = xgb[xgb.girdiler == "B"]
    ts = []
    for v in T.SIRA:
        m = np.ones(len(yte), bool) if v == "Hepsi" else (te_d.vaka == v).to_numpy()
        r = dict(deprem=v, n=int(m.sum()))
        for k_, t in ttah.items():
            r[k_] = mae(t[m], yte[m])
        xd = xgb if v == "Hepsi" else xgb[xgb.vaka == v]
        r["XGBoost (B)"] = mae(xd.XGBoost, xd[M.HEDEF])
        assert len(xd) == r["n"]
        ts.append(r)
    ts = pd.DataFrame(ts)
    print(ts.round(3).to_string(index=False))
    ts.to_csv(C / "sismolojik_turkiye.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    kantil_testi(ayar, egitim, y, g, katlar, tah["Bayes_ortanca"])


def kantil_testi(ayar, egitim, y, g, katlar, bayes_ortanca):
    """Kantil ortanca modeli (LightGBM, q = 0,5, Yaklaşım B) − diziye özgü G–R ortancası."""
    import quantile_model as Q
    yak = list(M.YAKLASIMLAR)[1]; gir = M.YAKLASIMLAR[yak]
    q = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(katlar, 1):
        p = Q.lgbm_ayar(ayar, yak, k)
        q[te] = M.kur("LightGBM", {**p, "objective": "quantile", "alpha": 0.5}).fit(
            egitim[gir].iloc[tr], y[tr]).predict(egitim[gir].iloc[te])
    print("Kantil ortanca MAE %.5f, diziye özgü G–R ortanca MAE %.5f" % (
        np.mean([mae(q[te], y[te]) for _, te in katlar]), np.mean([mae(bayes_ortanca[te], y[te]) for _, te in katlar])))
    hq, hb = np.abs(q - y), np.abs(bayes_ortanca - y)
    r = {**IT.kat_testi(hq, hb, katlar), **IT.dizi_testi(hq, hb, g, np.random.default_rng(M.TOHUM))}
    print(r)
    pd.DataFrame([dict(karsilastirma="Kantil ortanca (B) − Diziye özgü G–R ortanca", **r)]).to_csv(
        C / "sismolojik_kantil_testi.csv", index=False, encoding="utf-8-sig", float_format="%.6g")


if __name__ == "__main__":
    main()
