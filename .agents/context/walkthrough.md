# News ML Signal Engine — Faz 1 MVP Walkthrough

Faz 1 MVP (`feat/phase1-mvp` dalı), planlanan tüm cerrahi düzeltmeler ve sıfır veri sızıntısı garantileriyle uçtan uca kuruldu ve doğrulandı.

## Oluşturulan Modüller

| Dosya | Sorumluluk |
| --- | --- |
| [pyproject.toml](file:///c:/Users/User/Desktop/markeet_analyzeer/pyproject.toml) | Proje bağımlılıkları ve `pytest` yapılandırması |
| [pipeline.yaml](file:///c:/Users/User/Desktop/markeet_analyzeer/config/pipeline.yaml) | Tüm katmanların değiştirilebilir parametreleri + TR/EN Zero-Shot finansal prototip cümleleri |
| [config_loader.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/config_loader.py) | Pydantic v2 tip-güvenli konfigürasyon okuyucu |
| [00_normalize.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/00_normalize.py) | `master_news.parquet` (`published_at_utc+3` → UTC, `disclosureClass` KAP regex türetimi, `include_global_macro` MVP filtresi) ve 5 dk OHLCV + `XU100` (`float32`, `datetime64[ns, UTC]`) normalizasyonu |
| [01_embed.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/01_embed.py) | Colab T4 FP16 `BAAI/bge-m3` (`max_body_chars=1000`, 25k satırlık atomik Parquet checkpoint/resume, zero-copy `pa.ListArray.from_arrays`) + Zero-Shot finansal prototip skoru (`zs_fin_pos`, `zs_fin_neg`, `zs_fin_diff`) |
| [01_dedup_link.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/01_dedup_link.py) | **Önce** rol ayrımı (`1 <= len(tickers) <= 3` → `events_ticker`, `TR_MACRO` ve `len(tickers) >= 4` → `macro_stream`), **sonra** hisse bazlı (`by ticker`) 24s Cosine > 0.85 dedup + `source == "kap"` koruma bayrağı ve global makro dedup |
| [02_align_split.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/02_align_split.py) | Kapsam-bazlı bağımsız 5 dk makro ızgarası (`tr_macro_*` / `global_macro_*`), mevsimsellikten arındırılmış `closed="left"` + $\epsilon=10^{-6}$ 30g Z-skorları, Overnight hafta içi/hafta sonu `overnight_news_per_hour` + seyrek hisse 0-haber geceleri reindexing, `atr_pct`, `bar_close_ts <= published_at_utc` `merge_asof`, `overnight_regime` kilidi (`post_open_1005` / `pre_open_0955`) ve 30g warm-up |
| [03_labeling.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/03_labeling.py) | Slippagesız saf girişli (`next_bar_open` / `10:05 Open`), `max(k * atr_pct, 0.008)` bariyerli, `17:55` EOD Cap'li ve `label_end_ts_short`/`mid` üreten Alpha Triple Barrier etiketleyici |
| [04_train_wf.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/04_train_wf.py) | `label_end_ts` purge + `embargo_hours: 24` ile 3 parçalı kronolojik Walk-Forward (`Train → Calib → Test`), Train-only inner `TimeSeriesSplit` L2 `LogisticRegression` OOF text stacker (`[text_p_down, text_p_up]`) + `PCA(12)`, tek motor LightGBM (`class_weight=None`, `source`/`disclosureClass` kategorik), `FrozenEstimator` Platt Scaling (`cv="prefit"` fallback) |
| [05_backtest.py](file:///c:/Users/User/Desktop/markeet_analyzeer/pipeline/05_backtest.py) | Doğrudan başlık `P_up >= tau`, Faz 1 Long-Only (`allow_short=False`), BIST tavan/taban kilidi (`limit_lock_pct: 0.095` → `missed_fill`), giriş mumunu dahil eden kötümser SL/TP çakışma (= zarar), `%0.25` tek yön (`%0.50` gidiş-dönüş) maliyet, zorunlu **3'lü Ablation (`tech_only` vs `nlp_macro_only` vs `full_hybrid`) + Go/No-Go Kapısı (`PF > 1.25`)** |
| [colab_runner.ipynb](file:///c:/Users/User/Desktop/markeet_analyzeer/notebooks/colab_runner.ipynb) | Drive → `/content/work/data/` NVMe kopya, `%autoreload 2`, 25k Drive checkpoint'li FP16 embedding, 4 başlığın (`intraday_short/mid`, `overnight_short/mid`) tamamı için Walk-Forward + Ablation ve `artifacts/` + `reports/` Drive senkronizasyonu |

## Doğrulama Sonuçları

Tüm birim, veri sızıntısı, kenar durum ve sentetik uçtan uca testleri yerel CPU ortamında çalıştırıldı:

```text
pytest tests/ -v --tb=short
============================= 32 passed in 14.46s =============================
```

- **0 hata, 0 uyarı.**
- Her görev ayrı alt-ajan tarafından TDD ile yazıldı, bağımsız inceleme alt-ajanı tarafından denetlendi ve tespit edilen tüm kenar durumlar (non-ns Parquet zaman damgaları, `pd.NA`, `pa.ListArray.from_arrays` RAM optimizasyonu, seyrek hisse 0-haberli gece Z-skoru, giriş mumu SL taraması ve `TimeSeriesSplit` kronolojik sıralama) regresyon testleriyle kapatıldı.

## Google Drive + Colab T4'te Çalıştırma Adımları

1. Bu klasörü (`c:\Users\User\Desktop\markeet_analyzeer`) Google Drive'da `MyDrive/news-ml-signal-engine/` yoluna kopyala.
2. Ham `master_news.parquet` dosyanı `MyDrive/news-ml-signal-engine/data/raw_news/master_news.parquet`, 5 dk OHLCV + `XU100` dosyanı `MyDrive/news-ml-signal-engine/data/raw_ohlcv/ohlcv.parquet` altına koy.
3. Google Colab'da **T4 GPU** seçip [colab_runner.ipynb](file:///c:/Users/User/Desktop/markeet_analyzeer/notebooks/colab_runner.ipynb) dosyasını sırayla çalıştır.
4. Çıktı `reports/{head_name}/ablation_report.md` içinde **Full Hybrid > Tech-Only** ve **Profit Factor > 1.25** kapısı geçildiğinde Faz 2'ye (`GLOBAL_MACRO`, `serving/api.py`, 24s SQLite canlı dedup tamponu, 5 Playbook kodu) geçilebilir.
