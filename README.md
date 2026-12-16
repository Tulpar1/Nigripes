# Nigripes — BIST News & Market Hybrid ML Signal Engine

**Nigripes**, Borsa İstanbul (BIST100) hisse ve makro haber akışını 5 dakikalık bölünme-düzeltilmiş OHLCV + `XU100` verisiyle **sıfır veri sızıntılı (zero look-ahead)** biçimde hizalayarak, canlı işlem botlarına doğrudan emir yerine **5 deterministik Playbook sinyali (`1..5`)** üretmek üzere tasarlanmış hibrit bir ML sinyal motorudur.

---

## Öne Çıkan Mimari Özellikler

- **Sıfır Veri Sızıntısı Garantisi:** `Train (18a) → Purge(label_end_ts) + 24s Embargo → Calib (4a) → Purge + 24s Embargo → Test (6a)` 3 parçalı kronolojik Walk-Forward, `closed="left"` mevsimsellikten arındırılmış 30 günlük makro Z-skorları, `bar_close_ts <= published_at_utc` geriye dönük `merge_asof`.
- **İki Aşamalı NLP & LLM Özellik Çıkarımı (A100 Offline Cache):**
  - `BAAI/bge-m3` FP16 embedding + TR/EN Zero-Shot finansal prototip skorları (`zs_fin_pos`, `zs_fin_neg`, `zs_fin_diff`) + GPU PyTorch L2-LBFGS OOF text stacker (`text_p_up`).
  - `Qwen/Qwen2.5-7B-Instruct` (vLLM BF16) yapısal finansal haber skorlayıcı (`llm_direction`, `llm_surprise`, `llm_materiality`, `llm_is_catalyst`, `llm_impact_signed`).
- **Kurumsal Tabular Modelleme:**
  - `LightGBM + CatBoost` 50/50 Ensemble + López de Prado `|realized_alpha|` return-magnitude örnek ağırlıklandırması.
  - Durağan olmayan ham haber sayımları (`*_count_*`) ve TL ölçeğine bağımlı `atr_14` dışlanmış; `XU100` piyasa rejimi (`bench_ret_1h`, `bench_ret_1d`) ve LLM × fiyat/hacim etkileşimleri eklenmiştir.
  - Monotonluk korumalı, C# ONNX uyumlu `ScalarPlattCalibrator` (`One-Hot float32`).
- **Kötümser BIST Backtest:** Long-Only, `%0.12` tek yön (`%0.24` gidiş-dönüş) maliyet, `±%9.5` BIST tavan/taban kilidi (`missed_fill`), aynı mum SL/TP çakışmasında SL önceliği ve 3'lü Ablation (`tech_only` vs `nlp_macro_only` vs `full_hybrid`).

---

## Uçtan Uca Mimari

```mermaid
flowchart TD
    RAW_N["master_news_2022_plus.parquet (560k: TICKER + TR_MACRO + GLOBAL_MACRO)"] --> NORM["00_normalize.py (UTC, KAP Regex)"]
    RAW_P["ohlcv.parquet (100 BIST + XU100, 9.91M 5m bars, 64 splits adj)"] --> NORM_P["00_normalize.py (UTC, float32)"]

    NORM --> BGE["01_embed.py (BAAI/bge-m3 FP16 + Zero-Shot)"]
    NORM --> LLM["01b_llm_score.py (Qwen2.5-7B vLLM: dir, surp, mat, cat)"]

    BGE --> DEDUP["01_dedup_link.py (Role Split + 24h Cosine Dedup + KAP Guard)"]
    LLM --> DEDUP

    DEDUP --> ALIGN["02_align_split.py (5m Macro Z-Score Grid + XU100 Regime + post_open_1005)"]
    NORM_P --> ALIGN

    ALIGN --> LABEL["03_labeling.py (Asymmetric 2.2:1.5 Triple-Barrier, Absolute Mode, 17:55 EOD Cap)"]
    LABEL --> WF["04_train_wf.py (Purge+24h Embargo WF + GPU OOF Stacker + LGBM/CatBoost Ensemble + Monotone Platt)"]
    WF --> BT["05_backtest.py (Pessimistic BIST Backtest + 3-Way Ablation + Exit Diagnostics + Top-Rank)"]
    BT --> PB["Faz 2: serving/playbook.py (5 Playbook Codes) + SQLite Dedup + FastAPI + C# ONNX"]
```

---

## Veri Seti Özeti

| Bileşen | Kapsam | Detay |
| --- | --- | --- |
| **Fiyat Verisi (`ohlcv.parquet`)** | **100 BIST100 hissesi + `XU100`** | `9,910,744` temiz 5dk mum (`10:00–17:55`), 64 bedelsiz/bedelli bölünme geriye dönük düzeltilmiş, seans dışı ve bozuk bloklar temizlenmiş |
| **Haber Akışı (`master_news_2022_plus.parquet`)** | **~560,000 haber (2022–2026)** | `TICKER` (~60k) + `TR_MACRO` (~35k) + `GLOBAL_MACRO` (~465k) |
| **NLP & LLM Önbelleği** | Drive Parquet Checkpoints | `bge-m3` 1024-d embedding (`embeddings/` & `embeddings_global/`) + `Qwen2.5-7B-Instruct` yapısal skorları (`llm_scores/`) |

---

## Doğrulanmış Out-of-Sample (OOF) Sonuçları

Aşağıdaki metriklerin tamamı **sıfır sızıntılı Walk-Forward Test dilimleri** üzerinde, gidiş-dönüş `%0.24` maliyet, BIST `%9.5` tavan/taban kilidi ve aynı mum SL önceliği uygulanarak elde edilmiştir (`TP >= +2.2%`, `SL >= -1.5%`, `EOD Cap 17:55`):

| Kanal / Başlık | Varyant | Eşik (`tau`) | OOF İşlem | Precision | Profit Factor | Sharpe | Net Getiri |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`overnight_mid` (EOD)** | `tech_only` *(Qwen/KAP katalizör günleri + `XU100`)* | **0.50** | **28** | **67.86%** | **2.278** | **+2.069** | **+19.11%** |
| **`overnight_mid` (EOD)** | `tech_only` *(geniş eşik)* | **0.45** | **79** | **55.70%** | **1.207** | **+0.774** | **+10.70%** |
| **`overnight_mid` (EOD)** | `tech_only` *(Yüksek Etkili KAP Katalizörleri)* | **0.45** | **23** | **69.57%** | **1.990** | — | — |
| **`overnight_mid` (EOD)** | `full_hybrid` *(Temiz Global+TR Makro + NLP + Tech)* | **0.55** | **21** | **57.14%** | **1.260** | **+0.472** | **+3.30%** |
| **`overnight_short` (2s)** | `tech_only` *(açılış momentum + `XU100`)* | **0.40** | **5** | **80.00%** | **3.953** | **+1.434** | **+5.19%** |

### Temel Bulgular
1. **Haber/LLM + Fiyat Tepkisi Rolü:** BIST'te saf haber metni tek başına yön tahmininde sınırlı kalırken (`~0.50–0.53` AUC), **Qwen2.5-7B / KAP katalizör filtresi** ile **`XU100` piyasa rejimi + açılış/hacim tepkisi** birleştiğinde yüksek örneklemde (21–79 işlem) maliyet sonrası net alfa üretmektedir.
2. **Durağan Makro Z-Skorları:** Ham haber sayımları (`*_count_*`) çıkarılıp yalnızca 30 günlük durağan Z-skorları bırakıldığında `GLOBAL_MACRO` + `TR_MACRO` sinyali `full_hybrid` `@0.55`'i 21 işlemde **PF `1.260`** seviyesine taşımıştır.
3. **Kanal Ayrımı:** Gün içi (`intraday`) 5dk gecikmeli girişte maliyet sonrası `PF > 1.0` yakalanamadığı için canlı sinyal motoru **Overnight (`post_open_1005`)** kanalı üzerine kurgulanmıştır; Intraday yalnızca izleme/risk katmanı olarak tutulur.

---

## Proje Yapısı

```text
Nigripes/
├── config/
│   └── pipeline.yaml              # Merkezi tüm katman parametreleri & Zero-Shot prototipler
├── pipeline/
│   ├── config_loader.py           # Pydantic v2 tip-güvenli konfigürasyon okuyucu
│   ├── 00_normalize.py            # Haber şema doğrulama, UTC dönüşümü, KAP disclosureClass regex
│   ├── 01_embed.py                # FP16 BAAI/bge-m3 chunked embedding + Zero-Shot prototip skoru
│   ├── 01b_llm_score.py           # A100 vLLM Qwen2.5-7B-Instruct offline yapısal haber skorlayıcı
│   ├── 01_dedup_link.py           # Rol ayrımı (<=3 vs >=4) + hisse bazlı 24s Cosine dedup + KAP koruma
│   ├── 02_align_split.py          # 5dk makro Z-skoru ızgarası, XU100 rejimi, post_open_1005 router
│   ├── 03_labeling.py             # Asimetrik 2.2:1.5 Triple-Barrier etiketleyici (17:55 EOD Cap)
│   ├── 04_train_wf.py             # Purge+Embargo WF, GPU L2 stacker, LGBM+CatBoost ensemble, Platt
│   └── 05_backtest.py             # 30x hızlı kötümser BIST backtest, Exit Diagnostics & Top-Rank
├── notebooks/
│   └── colab_runner.ipynb         # Hibrit Drive + NVMe SSD Colab yürütücüsü (Cell 0 → Cell 8)
├── tests/                         # Birim, sızıntı ve uçtan uca sentetik testler
└── pyproject.toml
```

---

## Hızlı Başlangıç (Google Colab)

1. Veri dosyalarını (`master_news_2022_plus.parquet`, `ohlcv.parquet`) Google Drive'da `MyDrive/Nigripes/data/` altına yerleştirin.
2. [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) dosyasını Colab'da açın (embedding ve LLM skorları Drive'da `checkpoints/` altında önbelleklendikten sonra CPU veya GPU runtime ile 1–2 dakikada eğitim ve backtest tamamlanır).
3. Tüm çıktı raporları otomatik olarak `MyDrive/Nigripes/reports/{head_name}/ablation_report.md` altına kaydedilir.

---

## Yol Haritası — Faz 2 (Canlı Servis & C# Entegrasyonu)

- [ ] **`serving/playbook.py`:** 5 deterministik Playbook kodu (`1: STRONG_CATALYST_EOD`, `2: HYBRID_MACRO_CONFIRMED`, `3: OPENING_MOMENTUM_2H`, `4: WATCHLIST_MEDIUM`, `5: RISK_OFF_NO_TRADE`).
- [ ] **`serving/dedup_store.py`:** Restart-safe 24 saatlik SQLite canlı dedup tamponu.
- [ ] **`serving/api.py`:** FastAPI canlı sinyal endpoint'i.
- [ ] **C# ONNX Runtime:** LightGBM + CatBoost ONNX export (`zipmap=False`) ve `model_bundle.json` ile C# inference doğrulaması.
