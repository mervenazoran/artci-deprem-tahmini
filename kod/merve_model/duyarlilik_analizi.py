"""Danışman düzeltmeleri (8 Aralık 2026) için ek ve duyarlılık analizleri.

Mevcut sonuç dosyalarına ve demoya dokunmaz; bütün çıktılar sonuclar/duyarlilik/ klasörüne yazılır.
Bütün analizler makaledeki ile AYNI 5 katlı dizi bazlı bölmeyi ve AYNI Optuna ayarlarını kullanır.

Bölümler (komut satırından tek tek ya da hepsi çalıştırılabilir):
  oof        : Ana deneyin görülmemiş veri tahminleri (A ve B; RF, XGBoost, LightGBM, hibrit, basit yöntem).
               Diğer bölümler bu tahminleri kullanır (sonuclar/duyarlilik/oof_tahminler.csv).
  olay       : Madde 1 – "Olay öncesi" senaryosu: artçının kendi derinliği ve ana şoka uzaklığı OLMADAN
               (9 sismik girdi) bütün modeller yeniden değerlendirilir. Ayarlar Yaklaşım A'nınkilerdir.
               Ayrıca kantil aralıkları ve Türkiye testi.
  tur        : Madde 3 – Büyüklük türü duyarlılığı: (a) ana model hatası büyüklük türüne göre,
               (b) yalnız mb ve yalnız moment büyüklüğü (Mw*) artçılarla yeniden eğitim ve test.
  elbistan   : Madde 8 – Elbistan M7,5 bağımsız ana deprem kabul edilirse Türkiye sonuçları.
  gk         : Madde 9 – Sabit 30 gün yerine Gardner–Knopoff'un özgün zaman penceresiyle veri setinin
               yeniden kurulması ve modellerin yeniden değerlendirilmesi.
  istatistik : Madde 10 – Çoklu karşılaştırma (Holm) düzeltmesi ve etki büyüklükleri.
  bath       : Madde 11 – Sismolojik karşılaştırma: Båth yasası (en büyük artçı) ve Gutenberg–Richter
               beklenen değeri (her artçı).

Çalıştırma: .venv\\Scripts\\python.exe kod\\merve_model\\duyarlilik_analizi.py [bölüm ...]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sude_veri"))
import modelleme as M
import quantile_model as Q
import istatistik_testi as IT

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

CIKTI = M.KOK / "sonuclar" / "duyarlilik"
OOF = CIKTI / "oof_tahminler.csv"
UCLU = ["Random Forest", "XGBoost", "LightGBM"]
OLAY_ONCESI = [g for g in M.SISMIK if g not in ("artci_derinlik", "uzaklik_km")]
SINIFLAR = [(4.5, 5.0, "4,5–5,0"), (5.0, 5.5, "5,0–5,5"), (5.5, 6.0, "5,5–6,0"), (6.0, 99, "≥6,0")]
MW_TURLERI = ["mww", "mwc", "mw", "mwr", "mwb"]


def yukle():
    ayar = M.ayarlari_oku()
    df = pd.read_csv(M.VERI, low_memory=False)
    turkiye = df[df["turkiye_vakasi"].notna()].copy()
    egitim = df[df["turkiye_vakasi"].isna()].reset_index(drop=True)
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))
    return ayar, egitim, turkiye, y, g, katlar


def sinif_tablosu(y, p, alt=None, ust=None):
    satir = []
    for a, b, ad in SINIFLAR + [(0, 99, "Hepsi")]:
        m = (y >= a) & (y < b)
        r = dict(sinif=ad, n=int(m.sum()), sapma=float(np.mean(p[m] - y[m])), MAE=float(np.mean(np.abs(p[m] - y[m]))),
                 dusuk_tahmin_orani=float(np.mean(p[m] < y[m])))
        if alt is not None:
            r["PICP"] = float(np.mean((y[m] >= alt[m]) & (y[m] <= ust[m])))
        satir.append(r)
    return pd.DataFrame(satir)


def cv_modeller(egitim, y, katlar, girdiler, ayar, yak_ayar="A (sismik)", maske=None):
    """Bütün modeller için görülmemiş veri tahminleri. maske verilirse eğitim ve test yalnız o satırlarla yapılır."""
    X = egitim[girdiler]
    p = {}
    for ad, kur in M.modeller().items():
        t = np.full(len(y), np.nan)
        for k, (tr, te) in enumerate(katlar, 1):
            if maske is not None:
                tr, te = tr[maske[tr]], te[maske[te]]
            m = (M.model_kur(ad, yak_ayar, ayar, k) if ad in UCLU else kur()).fit(X.iloc[tr], y[tr])
            t[te] = m.predict(X.iloc[te])
        p[ad] = t
    p["Hibrit"] = np.mean([p[a] for a in UCLU], axis=0)
    return p


def ozet(p, y, katlar, maske=None):
    satir = []
    taban = None
    for ad, t in p.items():
        maes = []
        for _, te in katlar:
            te = te[maske[te]] if maske is not None else te
            maes.append(np.mean(np.abs(t[te] - y[te])))
        r = dict(model=ad, MAE=np.mean(maes), MAE_std=np.std(maes, ddof=1),
                 RMSE=np.mean([np.sqrt(np.mean((t[te[maske[te]] if maske is not None else te] -
                                                y[te[maske[te]] if maske is not None else te]) ** 2)) for _, te in katlar]))
        satir.append(r)
    s = pd.DataFrame(satir)
    taban = s.loc[s.model == "Önceki artçı ortalaması", "MAE"].iloc[0]
    s["basit_gore_iyilesme_%"] = (taban - s.MAE) / taban * 100
    return s


# ---------------------------------------------------------------- oof
def oof():
    ayar, egitim, _, y, g, katlar = yukle()
    p = IT.oof_tahminler(egitim, y, katlar, ayar)
    d = pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in p.items()})
    d.insert(0, "dizi_id", g); d.insert(1, "y", y); d.insert(2, "magType", egitim["magType"].values)
    d.insert(3, "ana_buyukluk", egitim["ana_buyukluk"].values)
    d.insert(4, "kat", 0)
    for k, (_, te) in enumerate(katlar, 1):
        d.loc[te, "kat"] = k
    CIKTI.mkdir(parents=True, exist_ok=True)
    d.to_csv(OOF, index=False, float_format="%.5f")
    print("Kaydedildi:", OOF)


def oof_oku():
    if not OOF.exists():
        oof()
    return pd.read_csv(OOF)


# ---------------------------------------------------------------- olay öncesi (madde 1)
def olay():
    ayar, egitim, turkiye, y, g, katlar = yukle()
    print("Olay öncesi girdiler:", OLAY_ONCESI)
    t0 = time.time()
    p = cv_modeller(egitim, y, katlar, OLAY_ONCESI, ayar)
    s = ozet(p, y, katlar)
    # karşılaştırma için aynı tablo ana deney (A) ile
    o = oof_oku()
    pa = {ad: o[f"A|{ad}"].to_numpy() for ad in UCLU + ["Hibrit", "Önceki artçı ortalaması"]}
    sa = ozet(pa, y, katlar)
    print(f"\n--- Olay öncesi (9 girdi) – CV ({time.time() - t0:.0f} sn) ---")
    print(s.round(4).to_string(index=False))
    print("\n--- Karşılaştırma: ana deney A (11 girdi) ---")
    print(sa.round(4).to_string(index=False))

    # en iyi ağaç modeli için düzeltilmiş t ve dizi önyüklemesi: olay öncesi XGBoost − basit; olay öncesi − A
    rng = np.random.default_rng(M.TOHUM)
    hata = lambda t: np.abs(t - y)
    test = []
    for ad, h1, h2 in [("Olay öncesi XGBoost − basit yöntem", hata(p["XGBoost"]), hata(p["Önceki artçı ortalaması"])),
                       ("Olay öncesi LightGBM − basit yöntem", hata(p["LightGBM"]), hata(p["Önceki artçı ortalaması"])),
                       ("Olay öncesi XGBoost − A XGBoost", hata(p["XGBoost"]), hata(pa["XGBoost"]))]:
        test.append(dict(karsilastirma=ad, **IT.kat_testi(h1, h2, katlar), **IT.dizi_testi(h1, h2, g, rng)))
    test = pd.DataFrame(test)
    print(test.round(5).to_string(index=False))

    # sınıf tablosu (XGBoost) ve kantil aralıkları
    alt, orta, ust = (np.zeros(len(y)) for _ in range(3))
    X = egitim[OLAY_ONCESI]
    for k, (tr, te) in enumerate(katlar, 1):
        a, o_, u, _ = Q.quantile_tahmin(Q.lgbm_ayar(ayar, "A (sismik)", k), X.iloc[tr], y[tr], X.iloc[te])
        alt[te], orta[te], ust[te] = a, o_, u
    sin = sinif_tablosu(y, p["XGBoost"], alt, ust)
    print("\n--- Olay öncesi XGBoost: büyüklük sınıfına göre ---")
    print(sin.round(3).to_string(index=False))
    q = dict(PICP=np.mean((y >= alt) & (y <= ust)), MPIW=np.mean(ust - alt), ortanca_MAE=np.mean(np.abs(orta - y)))
    print("Kantil:", {k: round(v, 4) for k, v in q.items()})

    # Türkiye testi
    Xt = turkiye[OLAY_ONCESI]
    tr_tahmin = {}
    for ad, kur in M.modeller().items():
        m = (M.model_kur(ad, "A (sismik)", ayar) if ad in UCLU else kur()).fit(X, y)
        tr_tahmin[ad] = m.predict(Xt)
    tr_tahmin["Hibrit"] = np.mean([tr_tahmin[a] for a in UCLU], axis=0)
    qa, qo, qu, _ = Q.quantile_tahmin(Q.lgbm_ayar(ayar, "A (sismik)"), X, y, Xt)
    yt = turkiye[M.HEDEF].to_numpy()
    tr_satir = []
    for vaka in ["Kahramanmaras_2023", "Izmit_1999", "Sisam_Izmir_2020", "Hepsi"]:
        m = np.ones(len(yt), bool) if vaka == "Hepsi" else (turkiye.turkiye_vakasi == vaka).to_numpy()
        r = dict(deprem=vaka, n=int(m.sum()))
        for ad, t in tr_tahmin.items():
            r[ad] = float(np.mean(np.abs(t[m] - yt[m])))
        r["PICP"] = float(np.mean((yt[m] >= qa[m]) & (yt[m] <= qu[m])))
        r["MPIW"] = float(np.mean(qu[m] - qa[m]))
        tr_satir.append(r)
    trd = pd.DataFrame(tr_satir)
    print("\n--- Olay öncesi: Türkiye testi (MAE) ---")
    print(trd.round(3).to_string(index=False))
    el = (turkiye.turkiye_vakasi == "Kahramanmaras_2023").to_numpy() & (yt >= 7)
    print("Elbistan: XGBoost", tr_tahmin["XGBoost"][el].round(2), "aralık", qa[el].round(2), qu[el].round(2))

    CIKTI.mkdir(parents=True, exist_ok=True)
    s.assign(deney="olay_oncesi").to_csv(CIKTI / "olay_oncesi_cv.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    test.to_csv(CIKTI / "olay_oncesi_testler.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    sin.to_csv(CIKTI / "olay_oncesi_siniflar.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.DataFrame([q]).to_csv(CIKTI / "olay_oncesi_kantil.csv", index=False, float_format="%.4f")
    trd.to_csv(CIKTI / "olay_oncesi_turkiye.csv", index=False, encoding="utf-8-sig", float_format="%.4f")


# ---------------------------------------------------------------- büyüklük türü (madde 3)
def tur():
    ayar, egitim, _, y, g, katlar = yukle()
    o = oof_oku()
    grup = np.where(o.magType == "mb", "mb", np.where(o.magType.isin(MW_TURLERI), "Mw", "diğer"))
    satir = []
    for gr in ["mb", "Mw", "diğer", "Hepsi"]:
        m = np.ones(len(y), bool) if gr == "Hepsi" else grup == gr
        for sin_a, sin_b, sin_ad in [(0, 99, "Hepsi"), (6.0, 99, "≥6,0")]:
            mm = m & (y >= sin_a) & (y < sin_b)
            if mm.sum() == 0:
                continue
            satir.append(dict(tur=gr, sinif=sin_ad, n=int(mm.sum()),
                              MAE_XGB_B=np.mean(np.abs(o["B|XGBoost"][mm] - y[mm])),
                              sapma_XGB_B=np.mean(o["B|XGBoost"][mm] - y[mm]),
                              MAE_basit=np.mean(np.abs(o["A|Önceki artçı ortalaması"][mm] - y[mm]))))
    a = pd.DataFrame(satir)
    a["iyilesme_%"] = (a.MAE_basit - a.MAE_XGB_B) / a.MAE_basit * 100
    print("--- (a) Ana model (XGBoost B) hatası, büyüklük türüne göre ---")
    print(a.round(3).to_string(index=False))

    # (b) yalnız mb / yalnız Mw ile yeniden eğitim (A girdileri, A ayarları)
    b_satir, b_sinif = [], []
    for gr in ["mb", "Mw"]:
        maske = (grup == gr)
        p = cv_modeller(egitim, y, katlar, M.SISMIK, ayar, maske=maske)
        s = ozet(p, y, katlar, maske=maske).assign(alt_kume=gr, n=int(maske.sum()))
        b_satir.append(s)
        st = sinif_tablosu(y[maske], p["XGBoost"][maske]).assign(alt_kume=gr)
        b_sinif.append(st)
        print(f"\n--- (b) Yalnız {gr} artçılar (n = {maske.sum()}) ---")
        print(s.round(4).to_string(index=False)); print(st.round(3).to_string(index=False))
    CIKTI.mkdir(parents=True, exist_ok=True)
    a.to_csv(CIKTI / "tur_ana_model.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.concat(b_satir).to_csv(CIKTI / "tur_alt_kume_cv.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.concat(b_sinif).to_csv(CIKTI / "tur_alt_kume_siniflar.csv", index=False, encoding="utf-8-sig", float_format="%.4f")


# ---------------------------------------------------------------- Elbistan (madde 8)
def elbistan():
    import on_isleme as O
    ayar, egitim, turkiye, y, g, katlar = yukle()
    kat = O.katalog_oku()
    ana = pd.read_csv(M.KOK / "veri" / "islenmis" / "ana_depremler.csv")
    km = ana[ana.turkiye_vakasi == "Kahramanmaras_2023"].iloc[0]
    k_art = turkiye[turkiye.turkiye_vakasi == "Kahramanmaras_2023"]
    el_id = k_art.loc[k_art.artci_buyukluk.idxmax(), "artci_id"]
    a1 = kat[kat.id == km.dizi_id].iloc[0]
    a2 = kat[kat.id == el_id].iloc[0]
    print(f"Ana deprem: M{a1.mag} {a1.time} | Elbistan: M{a2.mag} {a2.time}")
    L1, L2 = O.L_km(a1.mag), O.L_km(a2.mag)
    gun = pd.Timedelta(days=O.PENCERE_GUN)
    ad = kat[(kat.time > a1.time) & (kat.time <= a2.time + gun) & (kat.id != a2.id)].copy()
    ad["u1"] = O.uzaklik_km(ad.latitude, ad.longitude, a1.latitude, a1.longitude)
    ad["u2"] = O.uzaklik_km(ad.latitude, ad.longitude, a2.latitude, a2.longitude)
    ic1 = (ad.u1 <= L1) & (ad.time <= a1.time + gun)
    ic2 = (ad.u2 <= L2) & (ad.time > a2.time)
    # Elbistan'dan önce: yalnız M7,8 dizisi. Sonra: iki pencerede de olan olay daha yakın ana depreme verilir.
    ad["ana"] = np.where(ic1 & ic2, np.where(ad.u1 <= ad.u2, "K", "E"), np.where(ic1, "K", np.where(ic2, "E", "")))
    ad = ad[ad.ana != ""]
    satirlar = []
    for kod, a in [("K", a1), ("E", a2)]:
        d = ad[ad.ana == kod].sort_values("time").copy()
        d["ana_buyukluk"], d["ana_derinlik"], d["ana_enlem"], d["ana_boylam"] = a.mag, a.depth, a.latitude, a.longitude
        d["artci_buyukluk"], d["artci_derinlik"] = d["mag"], d["depth"]
        d["zaman_farki_saat"] = (d.time - a.time).dt.total_seconds() / 3600
        d["uzaklik_km"] = O.uzaklik_km(d.latitude, d.longitude, a.latitude, a.longitude)
        d["onceki_sayi"] = np.arange(len(d))
        gec = d["mag"].shift(1)
        d["onceki_ort"] = gec.expanding().mean()
        d["onceki_max"] = gec.cummax()
        d["onceki_artcidan_saat"] = d["time"].diff().dt.total_seconds() / 3600
        d["dizi"] = "Kahramanmaraş M7,8" if kod == "K" else "Elbistan M7,5"
        satirlar.append(d)
    yeni = pd.concat(satirlar)
    print(yeni.groupby("dizi").size())
    print("Özgün Kahramanmaraş dizisindeki artçı sayısı:", len(k_art))

    X = egitim
    sonuc = []
    yt = yeni[M.HEDEF].to_numpy()
    tahmin = {}
    for etiket, girdiler in [("A", M.SISMIK), ("Olay öncesi", OLAY_ONCESI)]:
        for ad_, kur in M.modeller().items():
            m = (M.model_kur(ad_, "A (sismik)", ayar) if ad_ in UCLU else kur()).fit(X[girdiler], y)
            tahmin[(etiket, ad_)] = m.predict(yeni[girdiler])
        tahmin[(etiket, "Hibrit")] = np.mean([tahmin[(etiket, a)] for a in UCLU], axis=0)
        qa, _, qu, _ = Q.quantile_tahmin(Q.lgbm_ayar(ayar, "A (sismik)"), X[girdiler], y, yeni[girdiler])
        tahmin[(etiket, "alt")], tahmin[(etiket, "ust")] = qa, qu
    for dz in ["Kahramanmaraş M7,8", "Elbistan M7,5", "Hepsi"]:
        m = np.ones(len(yt), bool) if dz == "Hepsi" else (yeni.dizi == dz).to_numpy()
        for etiket in ["A", "Olay öncesi"]:
            r = dict(dizi=dz, girdiler=etiket, n=int(m.sum()))
            for ad_ in list(M.modeller()) + ["Hibrit"]:
                r[ad_] = float(np.mean(np.abs(tahmin[(etiket, ad_)][m] - yt[m])))
            r["PICP"] = float(np.mean((yt[m] >= tahmin[(etiket, "alt")][m]) & (yt[m] <= tahmin[(etiket, "ust")][m])))
            r["en_buyuk_artci"] = float(yt[m].max())
            sonuc.append(r)
    s = pd.DataFrame(sonuc)
    print(s.round(3).to_string(index=False))
    # Özgün düzende aynı ölçüler (karşılaştırma için; Elbistan dahil 55 artçı)
    CIKTI.mkdir(parents=True, exist_ok=True)
    s.to_csv(CIKTI / "elbistan_bagimsiz.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    yeni.assign(XGB_A=tahmin[("A", "XGBoost")])[["dizi", "time", "mag", "magType", "XGB_A"]].to_csv(
        CIKTI / "elbistan_bagimsiz_artcilar.csv", index=False, encoding="utf-8-sig", float_format="%.3f")


# ---------------------------------------------------------------- Gardner–Knopoff zaman penceresi (madde 9)
def gk_sure_gun(m):
    """Gardner ve Knopoff (1974) zaman penceresi (gün)."""
    m = np.asarray(m, float)
    return np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))


def dizileri_bul_gk(df, son_zaman):
    """on_isleme.dizileri_bul ile aynı kurallar; tek fark: sabit 30 gün yerine büyüklüğe bağlı GK süresi.
    Ana deprem ancak penceresi katalog bitmeden kapanıyorsa (t + T(M) <= katalog sonu) kabul edilir."""
    import on_isleme as O
    zaman = df["time"].values.astype("datetime64[s]").astype(np.int64)
    enlem, boylam, mag = df["latitude"].values, df["longitude"].values, df["mag"].values
    T = gk_sure_gun(mag) * 86400
    dizi_id = np.full(len(df), -1); rol = np.array([""] * len(df), dtype=object)
    aktif = []   # [ana, t, enlem, boylam, L, mag, uyeler, bitis]
    buyuk = []   # (t, enlem, boylam, mag, bitis)
    akt_e = akt_b = akt_L = np.array([])

    def diziler_dizisi():
        return (np.array([a[2] for a in aktif]), np.array([a[3] for a in aktif]), np.array([a[4] for a in aktif]))

    degisti = True
    for i in range(len(df)):
        t = zaman[i]
        n0 = len(aktif)
        aktif = [a for a in aktif if t <= a[7]]
        if len(aktif) != n0:
            degisti = True
        buyuk = [b for b in buyuk if t <= b[4]]
        if degisti:
            akt_e, akt_b, akt_L = diziler_dizisi(); degisti = False
        sahip = None
        if len(aktif):
            u = O.uzaklik_km(enlem[i], boylam[i], akt_e, akt_b)
            ic = np.nonzero(u <= akt_L)[0]
            if len(ic):
                sahip = aktif[ic[0]]
        if sahip is not None and mag[i] > sahip[5]:
            aktif.remove(sahip); degisti = True
            for j in sahip[6]:
                dizi_id[j], rol[j] = -1, "oncu"
            if t + T[i] <= son_zaman:
                dizi_id[i], rol[i] = i, "ana"
                aktif.append([i, t, enlem[i], boylam[i], O.L_km(mag[i]), mag[i], [i], t + T[i]])
            else:
                rol[i] = "kesik"
        elif sahip is not None:
            dizi_id[i], rol[i] = sahip[0], "artci"; sahip[6].append(i)
        elif mag[i] >= O.ANA_ESIK and t + T[i] <= son_zaman:
            if not any(b[3] > mag[i] and O.uzaklik_km(enlem[i], boylam[i], b[1], b[2]) <= O.L_km(b[3]) for b in buyuk):
                dizi_id[i], rol[i] = i, "ana"
                aktif.append([i, t, enlem[i], boylam[i], O.L_km(mag[i]), mag[i], [i], t + T[i]]); degisti = True
        if mag[i] >= O.ANA_ESIK:
            buyuk.append((t, enlem[i], boylam[i], mag[i], t + T[i]))
    return dizi_id, rol


def gk():
    import on_isleme as O
    ayar = M.ayarlari_oku()
    df = O.katalog_oku()
    son = int(df["time"].max().value // 10**9)
    t0 = time.time()
    dizi_id, rol = dizileri_bul_gk(df, son)
    print(f"Ayırma {time.time() - t0:.0f} sn")
    ana, art = O.tablolari_kur(df, dizi_id, rol)
    print(f"GK zaman penceresi: {len(ana)} ana deprem, {(ana.artci_sayisi > 0).sum()} artçılı dizi, {len(art)} artçı")
    print(ana[ana.turkiye_vakasi != ""][["turkiye_vakasi", "mag", "artci_sayisi"]].to_string(index=False))
    CIKTI.mkdir(parents=True, exist_ok=True)
    art.to_csv(CIKTI / "gk_artcilar.csv", index=False)

    egitim = art[art.turkiye_vakasi.isna() | (art.turkiye_vakasi == "")].reset_index(drop=True)
    turkiye = art[art.turkiye_vakasi.notna() & (art.turkiye_vakasi != "")]
    y, g = egitim[M.HEDEF].to_numpy(), egitim["dizi_id"].to_numpy()
    katlar = list(GroupKFold(n_splits=M.KAT).split(egitim, y, g))
    sonuc = []
    for etiket, girdiler in [("A", M.SISMIK), ("Olay öncesi", OLAY_ONCESI)]:
        p = cv_modeller(egitim, y, katlar, girdiler, ayar)
        s = ozet(p, y, katlar).assign(girdiler=etiket)
        sonuc.append(s)
        print(f"\n--- GK penceresi, {etiket} ---"); print(s.round(4).to_string(index=False))
        if etiket == "A":
            sin = sinif_tablosu(y, p["XGBoost"])
            print(sin.round(3).to_string(index=False))
            sin.to_csv(CIKTI / "gk_siniflar.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
            # yalnız ilk 30 gündeki artçılarda (özgün düzenle doğrudan karşılaştırma için)
            m30 = egitim.zaman_farki_saat.to_numpy() <= 30 * 24
            s30 = ozet(p, y, katlar, maske=m30).assign(girdiler="A, yalnız ilk 30 gün")
            sonuc.append(s30)
            print("ilk 30 gün:"); print(s30.round(4).to_string(index=False))
            # Türkiye testi
            X = egitim[girdiler]; yt = turkiye[M.HEDEF].to_numpy()
            tr = []
            for ad, kur in M.modeller().items():
                m = (M.model_kur(ad, "A (sismik)", ayar) if ad in UCLU else kur()).fit(X, y)
                pt = m.predict(turkiye[girdiler])
                for vaka, d in turkiye.assign(p=pt).groupby("turkiye_vakasi"):
                    tr.append(dict(model=ad, deprem=vaka, n=len(d), MAE=np.mean(np.abs(d.p - d[M.HEDEF]))))
            tr = pd.DataFrame(tr).pivot(index="model", columns="deprem", values="MAE")
            print(tr.round(3).to_string())
            tr.to_csv(CIKTI / "gk_turkiye.csv", encoding="utf-8-sig", float_format="%.4f")
    ozet_ = pd.concat(sonuc)
    ozet_.to_csv(CIKTI / "gk_cv.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame([dict(ana_deprem=len(ana), artcili_dizi=int((ana.artci_sayisi > 0).sum()), artci=len(art),
                       egitim_artci=len(egitim), egitim_dizi=egitim.dizi_id.nunique(), turkiye_artci=len(turkiye),
                       ort=art.artci_buyukluk.mean(), std=art.artci_buyukluk.std(),
                       M6_orani=(art.artci_buyukluk >= 6).mean(),
                       medyan_gun=art.zaman_farki_saat.median() / 24)]).to_csv(
        CIKTI / "gk_veri_ozeti.csv", index=False, float_format="%.4f")


# ---------------------------------------------------------------- istatistik (madde 10)
def holm(p):
    p = np.asarray(p, float); n = len(p); sira = np.argsort(p)
    duz = np.empty(n); onceki = 0
    for r, i in enumerate(sira):
        onceki = max(onceki, min(1.0, (n - r) * p[i])); duz[i] = onceki
    return duz


def istatistik():
    _, egitim, _, y, g, katlar = yukle()
    o = oof_oku()
    h = {c: np.abs(o[c].to_numpy() - y) for c in o.columns if "|" in c}
    kars = [(f"{ad}: B − A", f"B|{ad}", f"A|{ad}") for ad in UCLU + ["Hibrit"]]
    kars += [("XGBoost (B) − basit yöntem", "B|XGBoost", "A|Önceki artçı ortalaması"),
             ("Hibrit (B) − XGBoost (B)", "B|Hibrit", "B|XGBoost")]
    eski = pd.read_csv(M.KOK / "sonuclar" / "makale" / "istatistik_testleri.csv")
    satir = []
    kod, idx = np.unique(g, return_inverse=True)
    n = np.bincount(idx)
    for ad, a, b in kars:
        d_dizi = np.bincount(idx, weights=h[a]) / n - np.bincount(idx, weights=h[b]) / n
        d = d_dizi[d_dizi != 0]
        w = stats.wilcoxon(d)
        r_rb = (np.sum(stats.rankdata(np.abs(d))[d > 0]) - np.sum(stats.rankdata(np.abs(d))[d < 0])) / np.sum(stats.rankdata(np.abs(d)))
        mae2 = h[b].mean()
        e = eski[eski.karsilastirma == ad].iloc[0]
        satir.append(dict(karsilastirma=ad, fark=h[a].mean() - mae2, goreli_fark_yuzde=(h[a].mean() - mae2) / mae2 * 100,
                          GA_alt=e.kat_GA_alt, GA_ust=e.kat_GA_ust, p_t=e.p_ttest_duzeltilmis, p_wilcoxon=w.pvalue,
                          p_wilcoxon_eski=e.p_wilcoxon_dizi, rank_biserial=r_rb,
                          dizi_kotu=int((d_dizi > 0).sum()), dizi_iyi=int((d_dizi < 0).sum()),
                          dizi_ortanca_fark=float(np.median(d_dizi))))
    s = pd.DataFrame(satir)
    s["p_t_holm"] = holm(s.p_t); s["p_wilcoxon_holm"] = holm(s.p_wilcoxon)
    pd.set_option("display.width", 250)
    print(s.round(5).to_string(index=False))
    CIKTI.mkdir(parents=True, exist_ok=True)
    s.to_csv(CIKTI / "istatistik_holm_etki.csv", index=False, encoding="utf-8-sig", float_format="%.6g")


# ---------------------------------------------------------------- Båth / G-R (madde 11)
def bath():
    _, egitim, turkiye, y, g, katlar = yukle()
    o = oof_oku()
    # (1) Her artçı için Gutenberg–Richter beklenen değeri: Mc + 1/(b ln10), b eğitim katından Aki–Utsu ile
    gr = np.zeros(len(y)); b_deger = []
    for tr, te in katlar:
        b = np.log10(np.e) / (y[tr].mean() - (4.5 - 0.05))
        b_deger.append(b)
        gr[te] = 4.5 - 0.05 + 1 / (b * np.log(10))
    satir = []
    for ad, p in [("G–R beklenen değeri", gr), ("Basit yöntem", o["A|Önceki artçı ortalaması"].to_numpy()),
                  ("XGBoost (B)", o["B|XGBoost"].to_numpy())]:
        satir.append(dict(yontem=ad, kume="Bütün artçılar", n=len(y), MAE=np.mean(np.abs(p - y)), sapma=np.mean(p - y)))
    # (2) Her dizinin en büyük artçısı: Båth yasası (Mana − 1,2) ve modelin o artçı için tahmini
    d = o.assign(i=np.arange(len(o)))
    en = d.loc[d.groupby("dizi_id").y.idxmax()]
    yb = en.y.to_numpy()
    for ad, p in [("Båth yasası (M_ana − 1,2)", en.ana_buyukluk.to_numpy() - 1.2),
                  ("Basit yöntem", en["A|Önceki artçı ortalaması"].to_numpy()), ("XGBoost (B)", en["B|XGBoost"].to_numpy())]:
        satir.append(dict(yontem=ad, kume="Her dizinin en büyük artçısı", n=len(yb), MAE=np.mean(np.abs(p - yb)),
                          sapma=np.mean(p - yb), dusuk_tahmin=np.mean(p < yb)))
    # yalnız en büyük artçısı M≥6 olan diziler
    m6 = yb >= 6
    for ad, p in [("Båth yasası (M_ana − 1,2)", en.ana_buyukluk.to_numpy() - 1.2), ("XGBoost (B)", en["B|XGBoost"].to_numpy())]:
        satir.append(dict(yontem=ad, kume="En büyük artçı M≥6 olan diziler", n=int(m6.sum()),
                          MAE=np.mean(np.abs(p[m6] - yb[m6])), sapma=np.mean(p[m6] - yb[m6]), dusuk_tahmin=np.mean(p[m6] < yb[m6])))
    s = pd.DataFrame(satir)
    print("b-değerleri (katlar):", np.round(b_deger, 3))
    print(s.round(3).to_string(index=False))
    # Türkiye dizilerinde Båth
    for vaka, dd in turkiye.groupby("turkiye_vakasi"):
        print(vaka, "M_ana", dd.ana_buyukluk.iloc[0], "Båth", round(dd.ana_buyukluk.iloc[0] - 1.2, 2), "gerçek en büyük", dd.artci_buyukluk.max())
    CIKTI.mkdir(parents=True, exist_ok=True)
    s.to_csv(CIKTI / "bath_gr.csv", index=False, encoding="utf-8-sig", float_format="%.4f")


BOLUMLER = dict(oof=oof, olay=olay, tur=tur, elbistan=elbistan, gk=gk, istatistik=istatistik, bath=bath)

if __name__ == "__main__":
    secim = [a for a in sys.argv[1:] if a in BOLUMLER] or list(BOLUMLER)
    for b in secim:
        print(f"\n================ {b} ================", flush=True)
        t0 = time.time()
        BOLUMLER[b]()
        print(f"[{b}] {time.time() - t0:.0f} sn", flush=True)
