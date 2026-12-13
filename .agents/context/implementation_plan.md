# News ML Signal Engine — Nihai Mimari Diyagram ve Uygulama Planı (v4 — Green Light MVP)

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mevcut temiz haber Parquet seti (`TICKER` ~60k + `TR_MACRO` ~38k = ~98k satır) ve 5 dakikalık düzeltilmiş OHLCV + `XU100` verisi üzerinde, sıfır veri sızıntılı Walk-Forward eğitim, Zero-Shot + OOF Stacking yönlü NLP özellikleri ve zorunlu **3'lü Ablation Backtest Kapısı (Tech-Only vs NLP+Macro vs Full Hybrid)** ile modelin gerçek finansal avantajını (Profit Factor $> 1.25$) Google Colab T4 üzerinde ~10 dakikada kanıtlayan, Drive'a doğrudan atılıp çalıştırılabilen Faz 1 MVP sistemini kurmak.

**Architecture:** Faz 1 (MVP) yalnızca tek motor (**LightGBM**), iki kollu veri ayrımı (**Event Trigger `TICKER`** `1 <= len(tickers) <= 3` + **Macro Context Stream `TR_MACRO`**) ve çift kanal / çoklu vade (**Intraday / Overnight** × **Short / Mid**) hattına odaklanır. `GLOBAL_MACRO` (460k), `serving/api.py`, ONNX export, 24s SQLite canlı dedup tamponu ve 5 Playbook kodu, Faz 1 Ablation kapısı geçildikten sonra **Faz 2** olarak devreye alınır.

**Tech Stack:** Python 3.12, PyTorch (Colab T4 FP16 `autocast`), `sentence-transformers` (`BAAI/bge-m3`), `pandas`/`pyarrow` (Parquet), `scikit-learn` (`LogisticRegression` L2 OOF Stacking, `PCA`, `CalibratedClassifierCV` + `FrozenEstimator` / `cv="prefit"` fallback), `lightgbm`, `pydantic`, `pyyaml`, `pytest`.

---

## Global Constraints

- **Drive-Ready & Colab-First:** Proje klasörü doğrudan `MyDrive/news-ml-signal-engine/` altına kopyalanır; `notebooks/colab_runner.ipynb` oturum başında Parquet dosyalarını Drive → `/content/work/data/` NVMe SSD'ye kopyalar ve sadece `embeddings/` checkpoint'lerini, `artifacts/` ve `reports/` çıktılarını Drive'a geri yazar (`.agents/rules/rule.md`).
- **Colab Checkpoint Kuralı:** `01_embed.py` her **25.000 satırda** bir ara Parquet parçası (`chunk_0000.parquet`, ...) yazar; oturum koparsa tamamlanmış parçaları atlayıp kaldığı yerden devam eder.
- **Faz 1 Veri Kapsamı (Hızlı MVP):** Varsayılan `include_global_macro: false` (`TICKER` ~60k + `TR_MACRO` ~38k ≈ 98k satır). `len(tickers) >= 4` olan çoklu-hisse/bülten haberleri `TICKER` olay tablosundan çıkarılıp makro/özet havuzuna alınır.
- **Eğitim–Canlı Saat Kilidi:** Varsayılan `overnight_regime: "post_open_1005"` (ilk 5 dk 10:00–10:05 barı + `opening_gap_ratio` + ilk 5 dk hacim özellik olarak kullanılır; giriş `10:05 Open`). Alternatif `pre_open_0955` seçilirse `opening_gap_ratio` tamamen devre dışı kalır ve giriş `10:00 Open` olur.
- **Saf Etiketleme & Kötümser BIST Backtest:** Triple Barrier `atr_pct = ATR / Close` + `min_barrier_pct >= 0.008` ile slippagesız saf giriş fiyatından hesaplanır, Intraday vadesi **`17:55` EOD Cap** ile kesilir ve her satıra etiketin kapandığı zaman **`label_end_ts`** yazılır. `05_backtest.py` içinde `%0.25` tek yön maliyet, aynı mum SL/TP çakışması (= zarar), BIST tavan/taban kilidi (`limit_lock_pct: 0.095` → `missed_fill`) ve Faz 1 **Long-Only (`allow_short: false`)** uygulanır.
- **3 Parçalı Kronolojik Walk-Forward (Purge + Zaman Bazlı Embargo) & Yönlü NLP:** Her fold `Train (18a) → Purge + 24s Embargo → Calibration (4a) → Purge + 24s Embargo → Test (6a)` şeklinde ayrılır (`label_end_ts` sarkan satırlar purge edilir). Yön körlüğünü aşmak için **Zero-Shot Finansal Prototip Skoru** (`zs_fin_diff`) + Train-only inner-CV **OOF L2 LogisticRegression** (`[text_p_down, text_p_up]`) + kompakt `PCA (12)` kullanılır. Varsayılan: tek motor `LightGBM`, `class_weight: null`, `FrozenEstimator` uyumlu **Platt Scaling (`sigmoid`)**.
- **Faz 2 Go/No-Go Kapısı:** `05_backtest.py` her çalışmada **Tech-Only**, **NLP+Macro-Only** ve **Full Hybrid** kıyaslamasını basar. Full Hybrid, maliyet sonrası Tech-Only baseline'ını net geçmeden ve `Profit Factor > 1.25` + fold istikrarı kanıtlanmadan Faz 2 (`serving/api.py`, ONNX, 5 Playbook kodu) yazılmaz.

## Review Focus

1. **Hisse Bazlı KAP Dedup & Makro Akış Ayrımı:** Farklı hisselerin benzer şablonlu KAP bildirimleri (`THYAO` vs `ASELS`) kesinlikle tekilleştirilip silinmemeli; aynı hissede Telegram önce düşse bile resmi `kap` metni/etiketi korunmalı; `len(tickers) >= 4` haberleri makro havuzuna gitmeli (`test_kap_different_tickers_not_deduped`, `test_kap_preserved_over_earlier_telegram`, `test_multi_ticker_filter_and_macro_asof`).
2. **Gerçek `master_news.parquet` Şema Uyumu, Rejim Kilidi & Mevsimselliksiz Z-Skoru:** `published_at_utc+3` → `published_at_utc` dönüşümü ve eksik `disclosureClass` kolonunun KAP `title` regex'inden türetilmesi hatasız çalışmalı; `pre_open_0955` seçiliyken `opening_gap_ratio` oluşmamalı; `tr_macro_vol_zscore` / `zs_fin_diff_zscore` `closed="left"` + `eps=1e-6` + gün içi seans bloğu (sabah/öğle/akşam) bazlı hesaplanmalı, Overnight'ta `news_per_hour` kullanılmalı ve ilk 30 gün warm-up olarak eğitimden dışlanmalı (`test_master_news_schema_and_disclosure_regex`, `test_overnight_regime_and_zscore_no_leak`, `test_zscore_diurnal_and_weekend_news_per_hour`).
3. **ATR% Birim Tutarlılığı, `label_end_ts` & 17:55 EOD Cap:** 15:30 haberinin 2–4 saatlik vadesi ertesi sabaha taşmamalı; her etiketli satırda `label_end_ts` bulunmalı; bariyer `atr_pct` ve minimum tabanla çalışmalı (`test_atr_pct_eod_cap_and_pure_entry`).
4. **Purge + `embargo_hours: 24` + `FrozenEstimator` & OOF Stacking Sızıntı Kontrolü:** `label_end_ts` bir sonraki dilime taşan satırlar purge edilmeli + 24 saat zaman bazlı embargo uygulanmalı; `sklearn 1.6+` uyumlu `FrozenEstimator` ile Platt Scaling çalışmalı (`test_wf_purge_embargo_hours_and_oof_no_leak`).
5. **BIST Tavan/Taban Kilidi (`0.095`), Long-Only, 25k Checkpoint Resume & 3'lü Ablation Kapısı:** Giriş barı `>= +9.5%` / `<= -9.5%` tavan/taban kilitliyse `missed_fill` sayılmalı; `allow_short=False` iken short açılmamalı; `01_embed.py` tamamlanan 25k chunk'ları atlamalı (`test_embed_checkpoint_resume`, `test_ablation_limit_lock_and_same_bar_sl`).

---

## 1. Uçtan Uca Mimari Diyagram (v3 — Faz 1 MVP + Faz 2 Kapısı)

```mermaid
flowchart TD
    subgraph P1["FAZ 1: MVP — Veri, Colab T4 Eğitim ve Ablation Doğrulaması (~98k Haber)"]
        subgraph L0["Katman 0: Şema Kontrol & OHLCV (00_normalize.py)"]
            RAW_N["master_news.parquet (published_at_utc+3, source, scope, tickers)"] --> VAL_N["UTC Dönüşümü + KAP disclosureClass Regex + MVP Filtre (TICKER + TR_MACRO)"]
            RAW_P["5dk OHLCV + XU100"] --> NORM_P["ohlcv.parquet (UTC, float32)"]
        end

        subgraph L2["Katman 2: Donmuş NLP + Zero-Shot Prototip (01_embed.py - Colab T4 FP16)"]
            VAL_N --> BGE["BAAI/bge-m3 (FP16, max_body_chars=1000, 25k Drive Checkpoint)"]
            BGE --> ZS["Zero-Shot Finansal Prototip Skoru (TR+EN Pozitif/Negatif Kosinüs Farkı)"]
            ZS --> EMB_PARQ["embeddings.parquet (1024-d + zs_fin_pos/neg/diff)"]
        end

        subgraph L1["Katman 1: Önce Rol Ayrımı, Sonra Katmanlı 24s Dedup (01_dedup_link.py)"]
            EMB_PARQ --> SPLIT{"Kapsam & Çoklu-Hisse Filtresi (ÖNCE AYIR)"}
            SPLIT -->|"TICKER ve 1 <= len(tickers) <= 3"| DEDUP_T["Hisse Bazlı (by ticker) 24s Cosine > 0.85 Dedup + KAP Koruma"]
            SPLIT -->|"TR_MACRO veya len(tickers) >= 4"| DEDUP_M["Global 24s Cosine > 0.85 Dedup"]
            DEDUP_T --> EVT["Olay Tablosu: Event Triggers (~60k)"]
            DEDUP_M --> MAC["Makro/Özet Bağlam Akışı (~38k+)"]
        end

        subgraph L1B["Katman 1b: 4 Yüksek Sinyalli Özellik + Rejim Kilidi (02_align_split.py)"]
            NORM_P --> TECH["Geriye Dönük Teknik Bağlam (Getiri, Hacim, ATR%, Alpha)"]
            MAC --> MGRID["5dk Makro Izgara (1s / 4s / Gece Özeti + 30g news_vol_zscore)"]
            EVT --> FEAT["merge_asof(backward) + source + disclosureClass + len(tickers)"]
            MGRID --> FEAT
            TECH --> FEAT
            FEAT --> ROUTER{"Kanal Router + Rejim Kilidi"}
            ROUTER -->|"Intraday: 10:05 - 17:30"| CH_IN["Kanal A: Intraday Olayları"]
            ROUTER -->|"Overnight (Varsayılan: post_open_1005)"| CH_OV["Kanal B: Overnight (+ opening_gap_ratio, ilk 5dk hacim)"]
        end

        subgraph L3["Katman 3: Saf Etiketleme (03_labeling.py)"]
            CH_IN --> TB_IN["Alpha +- max(k*ATR%, 0.8%) | Giriş: Next Open | EOD Cap 17:55 | + label_end_ts"]
            CH_OV --> TB_OV["Alpha +- max(k*ATR%, 0.8%) | Giriş: 10:05 Open | + label_end_ts"]
            TB_IN --> H_ALL["4 Hedef: intraday_short/mid & overnight_short/mid"]
            TB_OV --> H_ALL
        end

        subgraph L4["Katman 4 & 5: Purge + 24s Embargo WF + BIST Kötümser Ablation"]
            H_ALL --> WF["Train (18a) -> Purge+24s -> Calib (4a) -> Purge+24s -> Test (6a)"]
            WF --> STACK["Train-Only: Inner-CV L2 LogReg [text_p_down, text_p_up] + PCA (12) + zs_fin_diff"]
            STACK --> LGBM["4x LightGBM (Tek Motor, class_weight=None, source/disclosureClass kategorik)"]
            LGBM --> CAL["FrozenEstimator Platt Scaling (sigmoid) — Sadece Calib Dilimi"]
            CAL --> ABL["05_backtest.py: Long-Only | P_up >= tau | Tavan/Taban 9.5% Kilidi | %0.25 Maliyet"]
            ABL --> GATE{"GO / NO-GO KAPISI: Full Hybrid > Tech-Only VE PF > 1.25?"}
        end
    end

    subgraph P2["FAZ 2 (ERTELENDİ — Kapı Geçilince Kurulur)"]
        GATE -->|"EVET (Kanıtlandı)"| P2_EXP["GLOBAL_MACRO (460k) İterasyon 2 + serving/api.py + 24s SQLite Dedup + 5 Playbook Kodu + ONNX"]
        GATE -->|"HAYIR"| P2_STOP["Canlıya Alma — Özellik/Bariyer/Eşik İyileştirmesi"]
    end
```

---

## 2. Her Parçanın Açıklaması ve Değiştirilebilir Parametreleri (`config/pipeline.yaml`)

| Katman / Modül | Ne Yapar? | Girdi → Çıktı | Değiştirilebilir Parametreler (`config/pipeline.yaml`) |
| --- | --- | --- | --- |
| **Katman 0 — Sözleşme & OHLCV**<br>`pipeline/00_normalize.py` | Gerçek `master_news.parquet` (`published_at_utc+3`, `has_exact_time`, `source`, `language`, `title`, `body`, `scope`, `tickers`) şemasını doğrular, `published_at_utc` (UTC) üretir, eksik `disclosureClass` alanını KAP `title` regex'inden (`FINANSAL_RAPOR`, `YENI_IS`, `TEMETTU`, `SERMAYE`, `ODA_GENEL`, `DIGER_KAP`, `NON_KAP`) türetir ve 5 dk OHLCV + `XU100` normalize eder. | Ham `master_news.parquet` + OHLCV → `data/processed/news_mvp.parquet`, `data/raw_ohlcv/ohlcv.parquet` | `include_global_macro: false`, `ohlcv_interval: "5m"`, `benchmark_ticker: "XU100"`, `timezone_default: "Europe/Istanbul"` |
| **Katman 2 — FP16 Embedding + Zero-Shot Prototip**<br>`pipeline/01_embed.py` | Colab T4 FP16 ile `BAAI/bge-m3` 1024-d embedding çıkarır (`max_body_chars: 1000` ile KAP yasal girişinin ötesini yakalar); **her 25.000 satırda** Drive'a ara Parquet checkpoint yazar. Aynı vektörlerle TR+EN **Zero-Shot Finansal Prototip Skoru** (`zs_fin_pos`, `zs_fin_neg`, `zs_fin_diff`) hesaplar. | `news_mvp.parquet` → `data/embeddings/embeddings.parquet` (ve `chunks/`) | `embed_model: "BAAI/bge-m3"`, `batch_size: 64`, `checkpoint_every_rows: 25000`, `max_body_chars: 1000`, `pos_prototypes: [...]`, `neg_prototypes: [...]` |
| **Katman 1a — Önce Ayrım, Sonra Katmanlı 24s Dedup**<br>`pipeline/01_dedup_link.py` | **Önce** `TICKER` (`1 <= len(tickers) <= 3`) ve `TR_MACRO` / `len(tickers) >= 4` tablolarını ayırır. `events_ticker` için **hisse bazlı (`by ticker`)** 24s Cosine $> 0.85$ dedup + `source == "kap"` koruma bayrağı; `macro_stream` için **global** 24s dedup uygular. | `news_mvp.parquet` + `embeddings.parquet` → `events_ticker.parquet`, `macro_stream.parquet` | `dedup_window_hours: 24`, `dedup_cosine_threshold: 0.85`, `max_tickers_per_event: 3`, `preserve_kap_source: true` |
| **Katman 1b — Yüksek Sinyalli Özellikler & Rejim Kilidi**<br>`pipeline/02_align_split.py` | Her makro kapsamını (`TR_MACRO`, Faz 2'de `GLOBAL_MACRO`) ayrı 5 dk ızgaraya döker; `closed="left"` + $\epsilon=10^{-6}$ ile kapsam-bazlı bağımsız `tr_macro_vol_zscore` / `global_macro_vol_zscore` ve `*_zs_fin_diff_zscore` üretir (Intraday'de seans bloğu bazlı: sabah/öğle/akşam; Overnight'ta hafta içi ~16s vs hafta sonu ~64s+ kıyaslanabilirliği için `news_per_hour` üzerinden 30 gece Z-skoru; ilk 30 gün warm-up olarak eğitimden dışlanır). `events_ticker`'a `merge_asof(backward)` ile bağlar, `source`/`disclosureClass`/`ticker_count` korur, `atr_pct` ve `overnight_regime` kilidini uygular. | `events_ticker` + `macro_stream` + `ohlcv` → `intraday_features.parquet`, `overnight_features.parquet` | `overnight_regime: "post_open_1005" \| "pre_open_0955"`, `intraday_start: "10:05"`, `intraday_end: "17:30"`, `zscore_window_days: 30`, `zscore_min_periods_days: 7`, `warmup_days: 30`, `zscore_eps: 1e-6`, `macro_windows_minutes: [60, 240]`, `atr_period: 14`, `vol_anomaly_window: 20` |
| **Katman 3 — Saf Çoklu Vade Etiketleme**<br>`pipeline/03_labeling.py` | Slippage eklemeden saf giriş fiyatından (`next_bar_open` veya `10:05 Open`) Alpha ($R_{\text{hisse}} - R_{\text{endeks}}$) üzerinde **`± max(k * atr_pct, min_barrier_pct)`** Triple Barrier etiketleri üretir. Intraday vadesi **`17:55` EOD Cap** ile kesilir ve her satıra **`label_end_ts`** yazılır. | `*_features.parquet` + `ohlcv.parquet` → `intraday_labeled.parquet`, `overnight_labeled.parquet` | `short_horizon_bars: 3` (15m), `mid_horizon_bars: 24` (2h), `tp_atr_mult: 1.5`, `sl_atr_mult: 1.0`, `min_barrier_pct: 0.008`, `eod_cap_time: "17:55"` |
| **Katman 4 — Purge + 24s Embargo WF + OOF Stacking + LightGBM**<br>`pipeline/04_train_wf.py` | Her fold'da **`Train (18a) → Purge + 24s Embargo → Calib (4a) → Purge + 24s Embargo → Test (6a)`** böler (`label_end_ts` sarkan satırlar temizlenir). Sadece `Train` içinde inner-CV L2 `LogisticRegression` (`[text_p_down, text_p_up]`) + `PCA (12)` fit eder. Tek motor **LightGBM** (`class_weight: null`) eğitip `Calib` diliminde **`FrozenEstimator` Platt Scaling** (`cv="prefit"` fallback) uygular. | `*_labeled.parquet` → OOF tahminler (3 feature seti: Tech-Only, NLP+Macro, Full Hybrid) + `artifacts/` | `train_months: 18`, `calib_months: 4`, `test_months: 6`, `step_months: 6`, `embargo_hours: 24`, `inner_cv_splits: 4`, `logreg_c: 0.5`, `pca_components: 12`, `calibration_method: "sigmoid"` |
| **Katman 5 — Kötümser BIST Backtest & 3'lü Ablation Kapısı**<br>`pipeline/05_backtest.py` | Faz 1 **Long-Only (`allow_short: false`)**; her model başlığı kendi `P_up >= tau` eşiği ve kendi `(tp_atr_mult, sl_atr_mult, horizon_bars)` kurallarıyla doğrudan test edilir. `%0.25` tek yön maliyet, aynı mum SL/TP çakışması (= zarar) ve BIST **tavan/taban kilidi (`limit_lock_pct: 0.095` → `missed_fill`)** uygular; 3'lü Ablation tablosunu ve Go/No-Go kararını basar. | 3 feature setinin OOF tahminleri + `ohlcv.parquet` → `reports/ablation_report.json` & `.md` | `one_way_cost_bps: 25`, `min_confidence_tau: 0.65`, `limit_lock_pct: 0.095`, `allow_short: false`, `max_concurrent_positions: 5`, `pessimistic_same_bar_sl: true`, `min_profit_factor_gate: 1.25` |
| **Colab Runner**<br>`notebooks/colab_runner.ipynb` | Drive mount → `/content/work/data/` NVMe kopya → `%autoreload 2` ile `00`→`05` adımlarını tek tıkla çalıştırır; sadece `embeddings/chunks`, `artifacts/` ve `reports/` çıktısını Drive'a senkronlar. | Drive Parquet → Drive `artifacts/` & `reports/` | `DRIVE_PROJECT_DIR`, `LOCAL_WORK_DIR: "/content/work"` |

---

## 3. Görev Bazlı Uygulama Yol Haritası (Faz 1 MVP — 6 Odaklı Görev)

### Proje Klasör Yapısı (Faz 1)

```text
news-ml-signal-engine/
├── config/
│   └── pipeline.yaml            # Tüm katmanların değiştirilebilir parametreleri + Zero-Shot prototipler
├── data/                        # (Git-ignored; Colab'da Drive <-> /content senkron)
│   ├── raw_ohlcv/
│   ├── raw_news/
│   ├── embeddings/
│   └── processed/
├── pipeline/
│   ├── __init__.py
│   ├── config_loader.py         # Pydantic tip-güvenli config okuyucu
│   ├── 00_normalize.py          # Haber şema doğrulama + OHLCV/XU100 normalizasyon
│   ├── 01_embed.py              # Colab FP16 bge-m3 + 25k Checkpoint/Resume + Zero-Shot Prototip Skoru
│   ├── 01_dedup_link.py         # 24s Cosine dedup + TICKER (<=3) / MACRO (>=4 + TR_MACRO) ayrımı
│   ├── 02_align_split.py        # 5dk Makro Izgara + 30g news_vol_zscore + ATR% + source/disclosureClass + Rejim Kilidi
│   ├── 03_labeling.py           # Saf Alpha Triple Barrier (ATR% + 0.8% floor + 17:55 EOD Cap)
│   ├── 04_train_wf.py           # 3 Parçalı WF + Inner-CV L2 LogReg Stacking + PCA + LightGBM + Platt
│   └── 05_backtest.py           # Kötümser Backtest + Zorunlu 3'lü Ablation Tablosu & Go/No-Go Kapısı
├── notebooks/
│   └── colab_runner.ipynb       # Drive -> /content NVMe kopya + %autoreload 2 çalıştırıcı
├── artifacts/
├── reports/
├── tests/                       # Yerel CPU'da saniyeler içinde çalışan birim + sızıntı + E2E testleri
└── pyproject.toml
```

---

### Task 0: Proje İskeleti, Merkezi Konfigürasyon ve `master_news` Sözleşme Doğrulayıcı (`00_normalize.py`)

**Files:**
- Create: `pyproject.toml`, `config/pipeline.yaml`, `pipeline/__init__.py`, `pipeline/config_loader.py`, `pipeline/00_normalize.py`
- Test: `tests/test_normalize.py`

**Interfaces:**
- Produces:
  - `load_config(path: Path) -> PipelineConfig`
  - `validate_news_contract(df: pd.DataFrame, include_global_macro: bool = False) -> pd.DataFrame` (accepts `published_at_utc+3` → converts to `published_at_utc` UTC; derives `disclosureClass` via regex on KAP `title` if missing; assigns `NON_KAP` to non-KAP).
  - `normalize_ohlcv(df: pd.DataFrame, interval: str, tz_source: str) -> pd.DataFrame`

- [ ] **Step 1: Write failing tests** (`test_master_news_schema_and_disclosure_regex`, `test_mvp_filters_out_global_macro`, `test_ohlcv_utc_float32_schema`, `test_config_loads_defaults`).
- [ ] **Step 2: Run pytest** (`pytest tests/test_normalize.py -v`) — expected FAIL.
- [ ] **Step 3: Implement** `PipelineConfig`, `config/pipeline.yaml` (with `max_body_chars: 1000`, `embargo_hours: 24`, `limit_lock_pct: 0.095`, `allow_short: false`, TR+EN financial prototypes), and `00_normalize.py`.
- [ ] **Step 4: Run pytest** — expected PASS.
- [ ] **Step 5: Commit**.

---

### Task 1: Colab FP16 Embedding, 25k Checkpoint/Resume ve Zero-Shot Prototip Skoru (`01_embed.py`)

**Files:**
- Create: `pipeline/01_embed.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes: `news_mvp.parquet`, `PipelineConfig.nlp`
- Produces:
  - `compute_zero_shot_prototype_scores(embeddings: np.ndarray, pos_vecs: np.ndarray, neg_vecs: np.ndarray) -> pd.DataFrame` returning `zs_fin_pos`, `zs_fin_neg`, `zs_fin_diff`.
  - `extract_embeddings_chunked(news_df: pd.DataFrame, cfg: NlpConfig, output_dir: Path, encoder: EmbeddingBackend | None = None) -> Path` (writes `chunk_XXXX.parquet` every `checkpoint_every_rows`, skips completed chunks on resume, merges to `embeddings.parquet`).

- [ ] **Step 1: Write failing tests** (`test_embed_checkpoint_resume` verifying completed chunks are skipped on restart, `test_zero_shot_prototype_polarity` verifying positive news gets `zs_fin_diff > 0` and negative gets `< 0`).
- [ ] **Step 2: Run pytest** — expected FAIL.
- [ ] **Step 3: Implement** `pipeline/01_embed.py` with injectable `EmbeddingBackend`, `BgeM3Backend` (`torch.amp.autocast('cuda', dtype=torch.float16)`), chunked checkpoint/resume, and cosine prototype scoring.
- [ ] **Step 4: Run pytest** — expected PASS.
- [ ] **Step 5: Commit**.

---

### Task 2: Önce Rol Ayrımı (`<= 3` vs `>= 4`), Sonra Katmanlı 24 Saatlik Dedup (`01_dedup_link.py`)

**Files:**
- Create: `pipeline/01_dedup_link.py`
- Test: `tests/test_dedup_link.py`

**Interfaces:**
- Consumes: `news_mvp.parquet`, `embeddings.parquet`, `PipelineConfig.dedup`
- Produces:
  - `split_event_and_macro(news_df: pd.DataFrame, max_tickers_per_event: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]` (explodes `1 <= len(tickers) <= 3` to 1 row per ticker with `ticker_count`, `source`, `disclosureClass`; routes `TR_MACRO` and `len(tickers) >= 4` to `macro_stream_df`).
  - `deduplicate_events_by_ticker(events_df: pd.DataFrame, embeddings_map: dict[str, np.ndarray], window_hours: int, threshold: float, preserve_kap_source: bool = True) -> pd.DataFrame` (dedups strictly within each `ticker`; if a Telegram alert arrives 1 min before official `kap`, preserves `kap` text/disclosureClass with earliest timestamp).
  - `deduplicate_macro_global(macro_df: pd.DataFrame, embeddings_map: dict[str, np.ndarray], window_hours: int, threshold: float) -> pd.DataFrame`.

- [ ] **Step 1: Write failing tests** (`test_kap_different_tickers_not_deduped`, `test_kap_preserved_over_earlier_telegram`, `test_multi_ticker_filter_and_macro_asof`, `test_macro_global_dedup_24h`).
- [ ] **Step 2: Run pytest** — expected FAIL.
- [ ] **Step 3: Implement** `pipeline/01_dedup_link.py`.
- [ ] **Step 4: Run pytest** — expected PASS.
- [ ] **Step 5: Commit**.

---

### Task 3: 5dk Makro Izgara, 30g `news_vol_zscore`, ATR% ve Rejim Kilitli Router (`02_align_split.py`)

**Files:**
- Create: `pipeline/02_align_split.py`
- Test: `tests/test_align_split.py`

**Interfaces:**
- Consumes: `events_ticker.parquet`, `macro_stream.parquet`, `ohlcv.parquet`, `PipelineConfig.routing`
- Produces:
  - `build_macro_context_grid(macro_df: pd.DataFrame, cfg: RoutingConfig) -> pd.DataFrame` (grids each macro scope independently — `TR_MACRO` in Phase 1, `GLOBAL_MACRO` in Phase 2 — on a 5-min grid; computes strictly past `closed="left"` + `eps=1e-6` rolling 30d Z-scores `tr_macro_vol_zscore` / `global_macro_vol_zscore` and scope-specific `*_zs_fin_diff_zscore` stratified by intraday time-of-day blocks [morning/midday/afternoon] to avoid diurnal seasonality, plus `news_per_hour` 30-night Z-score for overnight weekday vs weekend/holiday comparability).
  - `compute_technical_context(ohlcv_df: pd.DataFrame, benchmark_ticker: str, cfg: RoutingConfig) -> pd.DataFrame` (strictly lagged returns, volume anomaly, **`atr_pct = ATR / Close`**, relative strength).
  - `route_and_align(events_df: pd.DataFrame, macro_grid_df: pd.DataFrame, tech_df: pd.DataFrame, cfg: RoutingConfig) -> tuple[pd.DataFrame, pd.DataFrame]` returning `(intraday_df, overnight_df)` with `source`, `disclosureClass`, `ticker_count`, regime-locked overnight features (`post_open_1005` vs `pre_open_0955`), and first `warmup_days: 30` excluded from training rows.

- [ ] **Step 1: Write failing tests** (`test_overnight_regime_and_zscore_no_leak`, `test_zscore_diurnal_and_weekend_news_per_hour`, `test_macro_backward_asof_only`, `test_overnight_weekend_rollup`, `test_missing_benchmark_bar_handled`).
- [ ] **Step 2: Run pytest** — expected FAIL.
- [ ] **Step 3: Implement** `pipeline/02_align_split.py`.
- [ ] **Step 4: Run pytest** — expected PASS.
- [ ] **Step 5: Commit**.

---

### Task 4: Saf Çoklu Vade Alpha Triple-Barrier Etiketleme (`03_labeling.py`)

**Files:**
- Create: `pipeline/03_labeling.py`
- Test: `tests/test_labeling.py`

**Interfaces:**
- Consumes: `intraday_df`, `overnight_df`, `ohlcv.parquet`, `PipelineConfig.labeling`
- Produces: `label_multi_horizon(events_df: pd.DataFrame, ohlcv_df: pd.DataFrame, channel: Literal["intraday", "overnight"], cfg: LabelingConfig) -> pd.DataFrame` adding `entry_price`, `entry_ts`, `label_end_ts_short`, `label_end_ts_mid`, `y_short`, `y_mid`, `realized_alpha_short`, `realized_alpha_mid`.

- [ ] **Step 1: Write failing tests** (`test_atr_pct_eod_cap_and_pure_entry` verifying: (a) 15:30 intraday event caps strictly at 17:55 same day, (b) `atr_pct` gives identical barrier % for 10 TL and 300 TL stocks with same relative volatility, (c) `min_barrier_pct: 0.008` floor applies, (d) zero slippage distortion in labels).
- [ ] **Step 2: Run pytest** — expected FAIL.
- [ ] **Step 3: Implement** `pipeline/03_labeling.py`.
- [ ] **Step 4: Run pytest** — expected PASS.
- [ ] **Step 5: Commit**.

---

### Task 5: 3 Parçalı Walk-Forward + OOF L2 Stacking + 3'lü Ablation Backtest + Colab Runner (`04_train_wf.py`, `05_backtest.py`, `notebooks/colab_runner.ipynb`)

**Files:**
- Create: `pipeline/04_train_wf.py`, `pipeline/05_backtest.py`, `notebooks/colab_runner.ipynb`
- Test: `tests/test_train_wf.py`, `tests/test_backtest.py`, `tests/test_e2e_synthetic.py`

**Interfaces:**
- Consumes: `intraday_labeled.parquet`, `overnight_labeled.parquet`, `ohlcv.parquet`, `PipelineConfig.training`, `PipelineConfig.backtest`
- Produces:
  - `generate_walk_forward_splits(timestamps: pd.Series, label_end_ts: pd.Series, cfg: TrainingConfig) -> list[WalkForwardFold]` (`train_idx`, `calib_idx`, `test_idx` with `label_end_ts` purge + `embargo_hours: 24`).
  - `train_ablation_suite(df: pd.DataFrame, target_col: str, label_end_col: str, cfg: TrainingConfig) -> dict[Literal["tech_only", "nlp_macro_only", "full_hybrid"], WalkForwardResult]` (runs LightGBM `class_weight=None` + `FrozenEstimator` Platt Scaling with `cv="prefit"` fallback; for NLP sets fits inner chronological OOF L2 `LogisticRegression` `[text_p_down, text_p_up]` + `PCA(12)` strictly on `Train`).
  - `run_ablation_backtest(ablation_results: dict, ohlcv_df: pd.DataFrame, horizon_bars: int, cfg: BacktestConfig) -> AblationReport` (direct head `P_up >= tau`, Long-Only `allow_short=False`, BIST `limit_lock_pct=0.095` → `missed_fill`, pessimistic SL/TP, Precision, Profit Factor, Sharpe, MaxDD, fold consistency, and `gate_passed: bool`).

- [ ] **Step 1: Write failing tests** (`test_wf_purge_embargo_hours_and_oof_no_leak`, `test_ablation_limit_lock_and_same_bar_sl`, `test_e2e_synthetic_pipeline_runs_and_emits_ablation_report`).
- [ ] **Step 2: Run pytest** — expected FAIL.
- [ ] **Step 3: Implement** `pipeline/04_train_wf.py`, `pipeline/05_backtest.py`, and `notebooks/colab_runner.ipynb`.
- [ ] **Step 4: Run full suite** (`pytest tests/ -v`) — expected ALL PASS.
- [ ] **Step 5: Commit**.

---

## 4. Faz 2 Yol Haritası (Ablation Kapısı Geçildikten Sonra)

Faz 1 Colab koşusunda **Full Hybrid > Tech-Only** ve **Profit Factor > 1.25** (fold'lar arası tutarlı) kanıtlandıktan sonra açılacak ikinci aşama:
1. `include_global_macro: true` ile 460k `GLOBAL_MACRO` katmanını ekleyip Ablation ile gerçek Sharpe/PF katkısını ölçme.
2. `serving/playbook.py` (5 Playbook kodu) + `serving/api.py` (FastAPI) + **24 saatlik SQLite / in-memory ring buffer canlı dedup tamponu** (restart-safe).
3. İhtiyaç halinde ONNX export (`onnxmltools`) ve CatBoost karşılaştırması.

---

## 5. Verification Plan

### Automated Tests (Yerel Windows CPU)
```bash
pytest tests/ -v --tb=short
```
- Tüm şema, checkpoint/resume, çoklu-hisse filtresi, rejim kilidi, EOD cap, 3 parçalı Walk-Forward sızıntı, OOF L2 stacking, kötümser SL/TP ve sentetik uçtan uca Ablation testleri CPU'da 30 saniyenin altında doğrulanır.

### Manual Verification (Google Drive + Colab T4 GPU)
- Klasörü `MyDrive/news-ml-signal-engine/` altına kopyalayıp `notebooks/colab_runner.ipynb` üzerinden gerçek `TICKER` (60k) + `TR_MACRO` (38k) verisiyle ~10 dakikalık uçtan uca koşuyu ve `reports/ablation_report.md` çıktısını doğrulama.
