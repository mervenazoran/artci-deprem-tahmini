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
python kod/merve_model/turkiye_testi.py     # Türkiye deprem dizileri üzerinde doğrulama
python kod/merve_model/shap_son_model.py    # son modelin SHAP açıklamaları
python kod/merve_model/makale_sekil_tablo.py   # makale şekilleri ve tabloları (TR)
python kod/merve_model/makale_figures_en.py    # makale şekilleri (EN)
```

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
