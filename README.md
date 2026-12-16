# Nigripes — BIST100 News & Market Hybrid ML Signal Engine

**Nigripes**, Borsa İstanbul (BIST100) hisse, KAP ve küresel/yerel makro haber akışını 5 dakikalık bölünme-düzeltilmiş OHLCV + `XU100` verisiyle **sıfır veri sızıntılı (zero look-ahead)** biçimde hizalayarak; canlı işlem botlarına yüksek kesinlikli (**Precision-First**) güven skoru, kötü sinyal vetosu ve **5 deterministik Playbook sinyali (`1..5`)** üretmek üzere tasarlanmış hibrit bir ML sinyal motorudur.

---

## Öne Çıkan Mimari Özellikler

- **Sıfır Veri Sızıntısı Garantisi:** `Train (18a) → Purge(label_end_ts) + 24s Embargo → Calib (4a) → Purge + 24s Embargo → Test (6a)` 3 parçalı kronolojik Walk-Forward, `closed="left"` mevsimsellikten arındırılmış 30 günlük makro Z-skorları, `bar_close_ts <= decision_ts_utc` geriye dönük `merge_asof`.
- **Çift Rejimli Zamanlama (Intraday + Overnight):**
  - **Overnight (`post_open_1005`):** Seans dışı haberleri açılış sonrası ilk 5dk tepki barıyla (`opening_gap_ratio`, `first_5m_ret`, `first_5m_vol_ratio`) birleştirir.
  - **Intraday (`post_news_5m`):** Gün içi haberleri haber sonrası ilk 5dk tepki barı (`news_bar_ret`, `news_bar_close_pos`, `news_bar_vol_ratio`) ve mikroyapıyla (`intraday_vwap_dev`, `dist_from_day_high`, `minutes_since_open`) teyit eder.
- **Çok Katmanlı NLP, LLM, KAP & Sektör Motoru:**
  - **`BAAI/bge-m3` FP16 + GPU Neural Stacker:** 1024-d embedding + TR/EN Zero-Shot skorları (`zs_fin_*`) + CUDA PyTorch **`MLP + L2-LBFGS`** OOF text stacker (`text_p_up`).
  - **`Qwen/Qwen2.5-14B-Instruct-AWQ` (vLLM):** 56,148 hisse haberinden 6 yapısal alan (`dir`, `surp`, `mat`, `cat`, `priced`, `conf` → `llm_impact_signed`).
  - **Bağımsız KAP Analizörü ([kap_analyzer.py](pipeline/kap_analyzer.py)):** Bedelsiz (+) vs Bedelli (-) ayrımı, tam `%` oranı, SPK onay aşaması, TERP faktörü (`compute_terp`), Yeni İş *hasılata oran (%)*, Temettü/Geri Alım/Teşvik/Ceza çıkarımı (`kap_signal_score`).
  - **Zero-Shot Sektör Yönlendiricisi ([sector_router.py](pipeline/sector_router.py)):** [bist_sectors.yaml](config/bist_sectors.yaml) ile 100/100 BIST hissesini 15 sektöre bağlar; nadir makro/küresel şokları (*örn. ihracat izni, Brent petrol, çelik kotası, faiz kararı*) sıfır look-ahead ile `sector_macro_shock_240m` & `sector_macro_vol_zscore` olarak taşır.
- **3'lü Tabular Ensemble & Kalibrasyon:** `LightGBM + CatBoost + XGBoost` (`p_up`, `p_up_std` model uzlaşısı) + López de Prado `|realized_alpha|` örnek ağırlıklandırması + monotonluk korumalı `ScalarPlattCalibrator` (`One-Hot float32`).
- **Kötümser BIST Backtest:** Long-Only, `%0.12` tek yön (`%0.24` gidiş-dönüş) maliyet, `±%9.5` tavan/taban kilidi (`missed_fill`), aynı mum SL/TP çakışmasında SL önceliği ve 3'lü Ablation (`tech_only` vs `nlp_macro_only` vs `full_hybrid`).

---

## Uçtan Uca Mimari

```mermaid
flowchart TD
    RAW_N["master_news_2022_plus.parquet (560k: TICKER + TR_MACRO + GLOBAL_MACRO)"] --> NORM["00_normalize.py + kap_analyzer.py"]
    RAW_P["ohlcv.parquet (100 BIST + XU100, 9.91M 5m bars, 64 splits adj)"] --> NORM_P["00_normalize.py (UTC, float32)"]

    NORM --> BGE["01_embed.py (BAAI/bge-m3 FP16 + Zero-Shot)"]
    NORM --> LLM["01b_llm_score.py (Qwen2.5-14B-AWQ: 6 fields)"]

    BGE --> DEDUP["01_dedup_link.py (Role Split + 24h Cosine Dedup + KAP Guard)"]
    LLM --> DEDUP

    DEDUP --> ALIGN["02_align_split.py + sector_router.py (Macro/Sector Grids + XU100 + post_open_1005 / post_news_5m)"]
    NORM_P --> ALIGN

    ALIGN --> LABEL["03_labeling.py (mfe_up +1.5% / -2.5%, 17:55 EOD Cap)"]
    LABEL --> WF["04_train_wf.py (Purge+24h Embargo + GPU MLP/L2 Stacker + LGBM/Cat/XGB Ensemble)"]
    WF --> BT["05_backtest.py (Pessimistic BIST Backtest + Precision-First Feed + KAP Breakdown)"]
    BT --> PB["Faz 2: serving/playbook.py + SQLite Dedup + FastAPI + C# ONNX"]
```

---

## Veri Seti Özeti

| Bileşen | Kapsam | Detay |
| --- | --- | --- |
| **Fiyat Verisi (`ohlcv.parquet`)** | **100 BIST100 hissesi + `XU100`** | `9,910,744` temiz 5dk mum (`10:00–17:55`), 64 bedelsiz/bedelli bölünme geriye dönük düzeltilmiş, seans dışı ve bozuk bloklar temizlenmiş |
| **Haber Akışı (`master_news_2022_plus.parquet`)** | **~560,000 haber (2022–2026)** | `TICKER` (~60k) + `TR_MACRO` (~35k) + `GLOBAL_MACRO` (~465k) |
| **NLP & LLM Önbelleği** | Drive Parquet Checkpoints | `bge-m3` 1024-d embedding (`embeddings_global/`) + `Qwen2.5-14B-Instruct-AWQ` 6-alan skorları (`llm_scores_14b/`) |

---

## Doğrulanmış Out-of-Sample (OOF) Sonuçları (`mfe_up` + Qwen-14B-AWQ + KAP + Sektör)

Tüm metrikler **sıfır sızıntılı Walk-Forward Test dilimleri** üzerinde, gidiş-dönüş `%0.24` maliyet, BIST `%9.5` tavan/taban kilidi ve aynı mum SL önceliği uygulanarak elde edilmiştir (`mfe_up`: `-2.5%` görmeden `+1.5%` yükseliş itkisi, `EOD Cap 17:55`).

| Kanal / Başlık | Varyant / Dilim | OOF İşlem / Olay | ROC-AUC / Hit Precision | Lift / PF / Net |
| --- | --- | :---: | :---: | :---: |
| **`intraday_short` (2s)** | `full_hybrid` — Qwen-14B Katalizör | 146 olay | **AUC `0.681`** | Tüm zamanların Intraday rekoru |
| **`intraday_short` (2s)** | `full_hybrid @0.30` | 43 işlem | **48.84% Prec** | **PF `1.371`, `+%7.78` net** |
| **`intraday_short` (2s)** | `full_hybrid` Top 10% / `tech` Consensus Top 5% | 140 / 72 olay | **31.43% / 33.33% Hit** | **+14.47 pp (1.85x) / +16.37 pp (1.97x)** |
| **`intraday_short` (2s)** | Bottom 5% Veto (`tech` / `full_hybrid`) | 72 olay | **5.56% / 6.94% Hit** | **%93–%94 isabetle kötü sinyal vetosu** |
| **`intraday_mid` (EOD)** | `full_hybrid` Consensus Top 5% / Top 2% | 72 / 31 olay | **41.67% / 38.71% Hit** | **+16.67 pp / +13.71 pp** |
| **`intraday_mid` (EOD)** | Qwen-14B Katalizör (`nlp_macro` / `full_hybrid`) | 17 / 23 işlem | **46.4–52.17% Prec** | **PF `1.609` / PF `1.298`** |
| **`intraday_mid` (EOD)** | **Bağımsız KAP (`score >= +1.2`)** | 64 işlem | **41.79% Hit (+16.79 pp)** | **PF `1.184`, `+%5.90` net** *(Bedelli Veto: %100)* |
| **`overnight_short` (2s)** | `full_hybrid` — Qwen-14B Katalizör | 249 olay | **AUC `0.659`** | Bottom 5% Veto (`tech`): **%8.81 (-17.25 pp)** |
| **`overnight_mid` (EOD)** | `full_hybrid @0.50` | 85 işlem | **51.76% Prec** | **PF `1.069`, `+%3.32` net** *(Top 2% Hit: %54.55–%56.06)* |
| **`overnight_mid` (EOD)** | **Bağımsız KAP Bedelli/Negatif Veto (`<= -0.8`)** | 10 olay | **10.00% Hit** | **-30.84 pp (%90 Veto)** |

> **Temel Quant Bulgusu:** `sector_macro_vol_zscore` her iki Intraday modelinde **#1 en önemli özellik** (%10.7–%11.8 Gain) konumuna yükselmiştir. `mfe_up` hedefi tek kapanışlı `directional_up` hedefine kıyasla hem AUC'yi (`+0.07` ile `+0.10`) hem de veto keskinliğini 2.5x artırmaktadır.

---

## Proje Yapısı

```text
Nigripes/
├── config/
│   ├── pipeline.yaml              # Merkezi tüm katman parametreleri & Zero-Shot prototipler
│   └── bist_sectors.yaml          # 100/100 BIST hissesi + BANVT için 15 sektör & makro duyarlılık haritası
├── pipeline/
│   ├── config_loader.py           # Pydantic v2 tip-güvenli konfigürasyon okuyucu
│   ├── 00_normalize.py            # Haber şema doğrulama, UTC dönüşümü, KAP disclosureClass regex
│   ├── kap_analyzer.py            # Bağımsız KAP analizörü (Bedelsiz/Bedelli/TERP/Yeni İş/Temettü/Geri Alım)
│   ├── sector_router.py           # Zero-Shot Haber -> Sektör -> Şirket makro şok yönlendiricisi
│   ├── 01_embed.py                # FP16 BAAI/bge-m3 chunked embedding + Zero-Shot prototip skoru
│   ├── 01b_llm_score.py           # vLLM Qwen2.5-14B-Instruct-AWQ 6-alan offline yapısal haber skorlayıcı
│   ├── 01_dedup_link.py           # Rol ayrımı (<=3 vs >=4) + hisse bazlı 24s Cosine dedup + KAP koruma
│   ├── 02_align_split.py          # 5dk makro Z-skoru ızgarası, XU100 rejimi, post_open_1005 & post_news_5m
│   ├── 03_labeling.py             # MFE / Directional / Asimetrik Triple-Barrier etiketleyici (17:55 EOD Cap)
│   ├── 04_train_wf.py             # Purge+Embargo WF, GPU MLP+L2 stacker, LGBM+Cat+XGB ensemble, Platt
│   └── 05_backtest.py             # Kötümser BIST backtest, Precision-First feed, KAP & Qwen-14B kırılımları
├── notebooks/
│   └── colab_runner.ipynb         # Hibrit Drive + NVMe SSD Colab yürütücüsü (Cell 0 → Cell 8)
├── tests/                         # Birim, sızıntı, KAP, sektör yönlendirici ve uçtan uca sentetik testler
└── pyproject.toml
```

---

## Hızlı Başlangıç (Google Colab)

1. Veri dosyalarını (`master_news_2022_plus.parquet`, `ohlcv.parquet`) Google Drive'da `MyDrive/Nigripes/data/` altına yerleştirin.
2. [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) dosyasını Colab'da açın (embedding ve Qwen-14B skorları Drive'da `checkpoints/` altında önbelleklendikten sonra tüm eğitim ve backtest ~2 dakikada tamamlanır).
3. Tüm çıktı raporları otomatik olarak `MyDrive/Nigripes/reports/{head_name}/ablation_report.md` altına kaydedilir.

---

## Yol Haritası — Faz 2 (Canlı Servis & Bot Beslemesi)

- [ ] **`serving/playbook.py`:** `p_up`, `p_up_std`, `kap_signal_score`, `sector_macro_shock_240m` ve `llm_is_catalyst` sinyallerinden bota güven skoru + 5 Playbook kodu (`1..5`) üreten karar motoru.
- [ ] **`serving/dedup_store.py`:** Restart-safe 24 saatlik SQLite canlı dedup tamponu.
- [ ] **`serving/api.py`:** FastAPI canlı sinyal endpoint'i (`/score/intraday`, `/score/overnight`, `/score/macro`, `/health`).
- [ ] **C# ONNX Runtime:** LightGBM + CatBoost + XGBoost ONNX export (`zipmap=False`) ve `model_bundle.json` ile C# inference doğrulaması.
