# Conversation Handoff — `Nigripes` (News ML Signal Engine)

> **Son Güncelleme:** 2026-12-15  
> **Kaynak Sohbetler:** `1abec3f5` (Faz 1 MVP iskeleti) → `6a35ae35` (100 Hisse, Qwen2.5-7B, GLOBAL_MACRO, CatBoost+LGBM Ensemble)  
> **Aktif Dal:** `master` (`origin`: `https://github.com/Tulpar1/Nigripes.git`)  
> **Google Drive / Colab:** `MyDrive/Nigripes` — `notebooks/colab_runner.ipynb`

---

## 1. Proje Amacı ve Nihai Hedef
BIST (TR) ve global haber akışını 5 dakikalık bölünme-düzeltilmiş OHLCV + `XU100` verisiyle **sıfır veri sızıntılı** (look-ahead bias olmadan) hizalayarak, canlı işlem botuna doğrudan emir açmak yerine **5 deterministik Playbook sinyali (`1..5`)** üretecek hibrit bir ML sinyal motoru kurmak.

- **Faz 1 (TAMAMLANDI — 2026-12-15):** 100 BIST100 hissesi + `XU100`, ~560k haber (`TICKER` + `TR_MACRO` + `GLOBAL_MACRO`), A100 offline `Qwen2.5-7B-Instruct` yapısal haber skorları ve `LightGBM + CatBoost` 50/50 ensemble ile 21–79 OOF işlemde kanıtlanmış, maliyet sonrası yüksek Profit Factor ve Sharpe elde edildi.
- **Faz 2 (SIRADAKİ ADIM):** `serving/playbook.py` (5 deterministik Playbook kodu), `serving/dedup_store.py` (24s SQLite canlı dedup tamponu), `serving/api.py` (FastAPI) ve **C# ONNX Runtime** (`export_onnx=True`, `zipmap=False`, `ScalarPlattCalibrator`, `One-Hot float32`) entegrasyonu.

---

## 2. Drive'da Hazır ve Kalıcı Önbellekler (`MyDrive/Nigripes/`)
A100'de çıkarılıp kalıcı olarak saklanan ağır veri/model çıktıları (tekrar GPU gerektirmez):
- **`data/ohlcv.parquet` (203.6 MB):** 101 sembol (**100 BIST hissesi + `XU100`**), `9,910,744` temiz 5dk mum (`10:00–17:55`). `64` düzeltilmemiş bedelsiz/bedelli bölünme geriye dönük düzeltildi, `167,637` seans dışı (`09:55`/`18:05`/`22:55`) bar, `4,767` bozuk ölçekli blok (`EUREN`, `HEKTS`) ve `184` geçersiz fiyat temizlendi.
- **`data/master_news_2022_plus.parquet` (130.7 MB):** 2022+ tüm `TICKER` (~60k), `TR_MACRO` (~35k) ve `GLOBAL_MACRO` (~465k) haberleri.
- **`checkpoints/embeddings/`:** 95k MVP (`TICKER + TR_MACRO`) `BAAI/bge-m3` FP16 embedding cache.
- **`checkpoints/embeddings_global/`:** 560k (`GLOBAL_MACRO` dahil) `BAAI/bge-m3` FP16 embedding cache.
- **`checkpoints/llm_scores/llm_scores.parquet`:** ~60k `TICKER` haberinin A100 `Qwen/Qwen2.5-7B-Instruct` (vLLM BF16) ile çıkarılmış yapısal skorları (`llm_direction`, `llm_surprise`, `llm_materiality`, `llm_is_catalyst`, `llm_impact_signed`).

---

## 3. 2026-12-15 Oturumunda Yapılan Mimari Yükseltmeler
1. **`pipeline/03_labeling.py` & `config/pipeline.yaml`:**
   - **Asimetrik bariyer tabanı:** `tp_pct = max(tp_atr_mult * atr_pct, tp_atr_mult * min_barrier_pct)` (`>= %2.2`) ve `sl_pct = max(sl_atr_mult * atr_pct, sl_atr_mult * min_barrier_pct)` (`>= %1.5`); `short_horizon_bars: 24` (2 saat), `mid_horizon_bars: 96` (EOD).
   - **Etiket–Backtest hizalaması:** `label_mode: "absolute"` (long-only backtest ile birebir hizalı mutlak getiri bariyeri).
   - **Gerçekçi BIST30/100 maliyeti:** `one_way_cost_bps: 12` (%0.24 gidiş-dönüş).
2. **`pipeline/01b_llm_score.py` & `pipeline/02_align_split.py`:**
   - A100 vLLM `Qwen2.5-7B-Instruct` offline haber skorlayıcı + 5.000 satırlık Drive checkpoint/resume + Overnight rollup (`llm_direction`, `llm_surprise`, `llm_materiality`, `llm_is_catalyst`, `llm_impact_signed`, `llm_impact_extreme`).
   - `XU100` piyasa rejimi (`bench_ret_1h`, `bench_ret_1d`) modele açıldı.
3. **`pipeline/04_train_wf.py`:**
   - **Monoton Platt Kalibrasyonu:** `C=1.0` + `coef <= 0` ise işaret çevirmeyi önleyen identity fallback (`a=-1.0, b=0.0`).
   - **GPU & Çoklu Çekirdek Hızlandırma:** CUDA PyTorch L2-LBFGS `_GpuL2LogReg` (1024-d OOF stacker A100 GPU'da), LightGBM `n_jobs: -1`, `logreg_c: 0.02`.
   - **Özellik hijyeni & Sinerji:** Ham TL ölçekli `atr_14` ve durağan olmayan `*_count_60m` / `*_count_240m` makro sayımları çıkarıldı (`compact_tech_features: true`, `drop_raw_macro_counts: true`); `GLOBAL_MACRO` yalnızca 30g durağan Z-skorlarıyla (`global_macro_vol_zscore`, `global_macro_zs_fin_diff_zscore`) giriyor. `full_hybrid` içine `syn_llm_dir_x_first5m`, `syn_llm_imp_x_vol`, `syn_llm_dir_x_gap` etkileşimleri eklendi.
   - **LLM Temiz Eğitim:** `exclude_routine_kap: true` iken `llm_materiality >= 1` veya `llm_is_catalyst == 1` olan gerçek etkili haberler tutulup prosedür spami dışlanıyor.
   - **López de Prado Return Weighting + Ensemble:** `sample_weight = clip(|realized_alpha|, 0.002, 0.05)` (`use_return_sample_weights: true`) ve 50/50 **`LightGBM + CatBoost` (`_BlendClassifier`)** (`use_catboost_ensemble: true`).
4. **`pipeline/05_backtest.py`:**
   - **30x hızlandırma:** 9.9M satırlık OHLCV `build_ticker_bars_index` ile 132 kez değil **1 kez** indeksleniyor (Cell 7 ~10 dk → ~1 dk).
   - Rapora **Exit Diagnostics (`Avg Win/Loss`, `TP%/SL%/Horizon%`)**, **Per-Fold Top-Rank (`Top 5%/10%/20%`)**, **Qwen2.5-7B Yüksek Etki Katalizör Kırılımı** ve **Top-10 Feature Importance (Gain)** eklendi.
5. **`notebooks/colab_runner.ipynb`:**
   - Cell 0 (`HF_TOKEN` Colab Secret login), Cell 4 izole `embeddings_global/` cache, Cell 4b (`Qwen2.5-7B` vLLM scorer) ve `catboost` kurulumu eklendi.

---

## 4. Kanıtlanmış Son OOF Sonuçları (100 Hisse + Qwen2.5-7B + Temiz Global Makro + Ensemble)

| Başlık & Varyant | Eşik (`tau`) | OOF İşlem | Precision | Profit Factor | Sharpe | Net Getiri |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`overnight_mid` — `tech_only`** *(Qwen/KAP katalizör günleri + `XU100`)* | **0.50** | **28** | **67.86%** | **2.278** | **+2.069** | **+19.11%** |
| **`overnight_mid` — `tech_only`** *(geniş eşik)* | **0.45** | **79** | **55.70%** | **1.207** | **+0.774** | **+10.70%** |
| **`overnight_mid` — KAP Katalizör (`tech_only`)** | **0.45** | **23** | **69.57%** | **1.990** | — | — |
| **`overnight_mid` — `full_hybrid`** *(Temiz Global+TR Makro + NLP + Tech)* | **0.55** | **21** | **57.14%** | **1.260** | **+0.472** | **+3.30%** |
| **`overnight_short` — `tech_only`** *(2 saat)* | **0.40** | **5** | **80.00%** | **3.953** | **+1.434** | **+5.19%** |

**Temel Quant Bulgusu:** BIST'te haber/LLM tek başına yön tahmininde sınırlı kalırken, **Qwen/KAP katalizör filtresi + `XU100` piyasa rejimi + açılış/hacim fiyat tepkisi + durağan makro Z-skorları** birleştiğinde yüksek örneklemde (21–79 işlem) maliyet sonrası net ve kararlı alfa üretiyor.

---

## 5. Kaldığımız Yer & Sonraki Adımlar (Faz 2)
- [ ] **`serving/playbook.py`:** 5 deterministik Playbook kodu (`1..5`) üreten karar katmanını kur:
  - `1 — STRONG_CATALYST_EOD`: `overnight_mid` `p_up >= 0.50`
  - `2 — HYBRID_MACRO_CONFIRMED`: `overnight_mid` `full_hybrid >= 0.55`
  - `3 — OPENING_MOMENTUM_2H`: `overnight_short` `p_up >= 0.40`
  - `4 — WATCHLIST_MEDIUM`: `overnight_mid` `0.45 <= p_up < 0.50`
  - `5 — RISK_OFF_NO_TRADE`: Endeks/Global makro şoku (`bench_ret_1d` / `global_macro_vol_zscore`)
- [ ] **`serving/dedup_store.py`:** Restart-safe 24 saatlik SQLite canlı dedup tamponu.
- [ ] **`serving/api.py`:** FastAPI canlı sinyal servisi.
- [ ] **C# ONNX Export:** `export_onnx=True` (`onnxmltools`, LightGBM + CatBoost / `model_bundle.json`) ve C# inference entegrasyonu.
