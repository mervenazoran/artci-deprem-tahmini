# Artçı Deprem Büyüklüğünün Tahmini için Deprem Dizisi Farkındalıklı Makine Öğrenmesi

**Sequence-Aware Machine Learning for Aftershock Magnitude Estimation**

Merve Naz Oran · Sude Anlaş · Hasan Erkeş · Turgut Pura
İstanbul Gedik Üniversitesi, Mühendislik Fakültesi, Bilgisayar Mühendisliği Bölümü

Bu depo, aynı adlı makalede kullanılan veri hazırlama, modelleme ve analiz kodlarını, sonuç tablolarını, eğitilmiş son modeli ve Streamlit demo arayüzünü içerir.

*This repository contains the data preparation, modeling and analysis code, result tables, the trained final model and the Streamlit demo interface used in the article of the same name. Code comments and file names are in Turkish.*

## Kurulum / Installation

Python 3.11 gerekir.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Demoyu çalıştırma / Running the demo

```
streamlit run kod/hasan_arayuz/app.py
```

Windows'ta kurulumdan sonra `demo_baslat.bat` dosyasına çift tıklamak da yeterlidir.

## Analizleri yeniden üretme / Reproducing the analyses

```
python kod/sude_veri/veri_cekme.py          # USGS ComCat kataloğunu indirir       → veri/ham/
python kod/sude_veri/on_isleme.py           # ana deprem ve artçıları ayırır       → veri/islenmis/
python kod/sude_veri/dis_faktorler.py       # ay evresi ve hava durumu ekler
python kod/merve_model/optuna_ayar.py       # (isteğe bağlı) hiperparametre araması
python kod/merve_model/modelleme.py         # RF / XGBoost / LightGBM modelleri    → sonuclar/, modeller/
python kod/merve_model/hibrit_model.py      # hibrit model
python kod/merve_model/quantile_model.py    # tahmin aralıkları (PICP, MPIW)
python kod/merve_model/istatistik_testi.py  # istatistiksel karşılaştırmalar
python kod/merve_model/turkiye_testi.py     # ilk üç Türkiye dizisinde test
python kod/merve_model/son_model_bes_dizi.py  # demodaki son model: beş Türkiye dizisi hariç eğitilir → modeller/
python kod/merve_model/shap_son_model.py    # son modelin SHAP açıklamaları
python kod/merve_model/makale_sekil_tablo.py   # makale şekilleri ve tabloları (TR)
python kod/merve_model/makale_figures_en.py    # makale şekilleri (EN)
python kod/merve_model/duyarlilik_analizi.py   # olay öncesi senaryo (C), büyüklük türü, Elbistan, GK penceresi, Holm, Båth
python kod/merve_model/duyarlilik_gr_testi.py  # Gutenberg–Richter karşılaştırma testleri
python kod/merve_model/turkiye_bes_dizi.py     # beş Türkiye dizisinde test (Tablo 9)
python kod/merve_model/duyarlilik_tablo_degerleri.py  # Tablo 4 ve Tablo 7'nin ek satırları
python kod/merve_model/sabit_ortanca.py              # sabit ortanca (4,8) ve kantil ortanca karşılaştırması
python kod/merve_model/makale_guncel_sekiller.py      # Şekil 4 ve Şekil 7'nin beş dizili hâli
python kod/merve_model/sismolojik_karsilastirma.py    # Reasenberg–Jones ve diziye özgü G–R karşılaştırması (Tablo 4, Tablo 9)
python kod/merve_model/ortak_mw_analizi.py            # Scordilis (2006) ile ortak Mw ölçeğinde duyarlılık (Tablo 10)
```

Kodlar yukarıdaki sırayla çalıştırılmalıdır. `modelleme.py` model dosyalarını ilk üç Türkiye dizisi hariç kaydeder; `son_model_bes_dizi.py` bunların üzerine demoda kullanılan, beş dizi hariç eğitilmiş son modeli yazar. `makale_guncel_sekiller.py`, `makale_sekil_tablo.py`'nin ürettiği Türkiye şeklini beş diziyle yeniden çizdiği için ondan sonra çalıştırılır. `duyarlilik_analizi.py` içindeki Elbistan ve Gardner–Knopoff bölümleri ile `ortak_mw_analizi.py` ham kataloğa ihtiyaç duyar; bu nedenle önce `veri_cekme.py` çalıştırılmalıdır. Hava verisinin indirilmesi (`dis_faktorler.py`) uzun sürdüğü için işlenmiş veri `veri/islenmis/` klasöründe hazır verilmiştir; model ayarları da `sonuclar/tablolar/optuna_ayarlar.json` dosyasındadır.

*Run the scripts in the order above. `son_model_bes_dizi.py` overwrites the model files written by `modelleme.py` with the final demo model, trained without the five Turkish sequences. The Elbistan and Gardner–Knopoff parts of `duyarlilik_analizi.py` and `ortak_mw_analizi.py` need the raw catalog (`veri_cekme.py`). The processed data and the Optuna settings are included, so the weather download and the hyperparameter search can be skipped.*

## Klasörler / Folders

- `kod/sude_veri/`: veri indirme, ön işleme, dış faktörler (data collection and preprocessing)
- `kod/merve_model/`: modelleme ve analizler (modeling and analyses)
- `kod/hasan_arayuz/`: Streamlit demo ve SHAP ekranı (demo interface)
- `sonuclar/`: sonuç tabloları, makale şekilleri ve tabloları (results, figures, tables)
- `modeller/`: eğitilmiş modeller (trained models)
- `veri/`: demonun çalışması için gereken işlenmiş veri, fay haritası ve örnek hava verileri. Ham katalog ve tüm hava verileri boyutları nedeniyle depoya eklenmemiştir; yukarıdaki kodlarla yeniden indirilebilir.

## Veri kaynakları / Data sources

- Deprem kataloğu: USGS ANSS Comprehensive Earthquake Catalog (ComCat), https://earthquake.usgs.gov/fdsnws/event/1/
- Hava durumu: Open-Meteo arşiv servisi (ERA5), https://open-meteo.com/
- Ay ve Güneş konumları: PyEphem
