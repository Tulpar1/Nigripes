# Conversation Handoff — `Nigripes` (News ML Signal Engine)

> **Son Güncelleme:** 2026-12-16  
> **Kaynak Sohbetler:** `1abec3f5` (Faz 1 MVP) → `6a35ae35` (100 Hisse, Precision-First, Qwen2.5-14B-AWQ, Intraday `post_news_5m`, Bağımsız KAP Modülü, Zero-Shot Sektör Yönlendirici)  
> **Aktif Dal:** `main` (`origin`: `https://github.com/Tulpar1/Nigripes.git`, `master` ile merge edildi)  
> **Google Drive / Colab:** `MyDrive/Nigripes` — `notebooks/colab_runner.ipynb`

---

## 1. Proje Amacı ve Nihai Hedef
BIST100 (TR) ve global haber akışını 5 dakikalık bölünme-düzeltilmiş OHLCV + `XU100` verisiyle **sıfır veri sızıntılı** (look-ahead bias olmadan) hizalayarak, canlı işlem botunun kendi risk/çıkış mantığını besleyecek **yüksek kesinlikli (Precision-First) güven skoru, veto sinyali ve 5 deterministik Playbook kodu (`1..5`)** üretmek.

- **Kullanıcı Öncelikleri (2026-12-16):**
  1. **Precision-First:** Tek başına Profit Factor yerine, downstream bota yüksek isabetli yukarı itki sinyali (`p_up`, `p_up_std` konsensüs) ve kötü sinyal vetosu (`Bottom 5%`, `KAP Bedelli Veto`) sağlamak.
  2. **Intraday + Overnight Birlikte:** Intraday kanalı (`post_news_5m` tepki-barı teyidi + mikroyapı + Qwen-14B + Sektör Şoku) kârlı ve yüksek AUC'li hale getirildi; artık hem Intraday hem Overnight aktif.
- **Faz 1 & Faz 1.5 (TAMAMLANDI — 2026-12-16):** 100 BIST100 hissesi + `XU100`, ~560k haber, `Qwen2.5-14B-Instruct-AWQ` (6 alan), `LightGBM + CatBoost + XGBoost` 3'lü ensemble, GPU `MLP + L2` text stacker, Bağımsız KAP Analizörü (`kap_analyzer.py`) ve Zero-Shot Sektör Yönlendirici (`sector_router.py`).
- **Faz 2 (SIRADAKİ ADIM):** `serving/playbook.py` (güven skoru + 5 Playbook kodu, Intraday + Overnight + KAP + Sektör Şoku), `serving/dedup_store.py` (24s SQLite dedup), `serving/api.py` (FastAPI), ve opsiyonel C# ONNX export.

---

## 2. Drive'da Hazır ve Kalıcı Önbellekler (`MyDrive/Nigripes/`)
Tekrar GPU gerektirmeyen kalıcı önbellekler:
- **`data/ohlcv.parquet` (203.6 MB):** 101 sembol (**100 BIST100 hissesi + `XU100`**), `9,910,744` temiz 5dk mum (`10:00–17:55`). `64` bölünme geriye dönük düzeltilmiş, `167,637` seans dışı bar, `4,767` bozuk blok (`EUREN`, `HEKTS`) ve `184` geçersiz fiyat temizlendi.
- **`data/master_news_2022_plus.parquet` (130.7 MB):** 2022+ tüm `TICKER` (~60k), `TR_MACRO` (~35k) ve `GLOBAL_MACRO` (~465k) haberleri.
- **`checkpoints/embeddings/`:** 95k MVP `BAAI/bge-m3` FP16 cache.
- **`checkpoints/embeddings_global/`:** 560k (`GLOBAL_MACRO` dahil) `BAAI/bge-m3` FP16 cache.
- **`checkpoints/llm_scores/`:** ~56k `TICKER` haberinin `Qwen/Qwen2.5-7B-Instruct` skorları.
- **`checkpoints/llm_scores_14b/llm_scores.parquet`:** 56,148 `TICKER` haberinin **`Qwen/Qwen2.5-14B-Instruct-AWQ`** ile çıkarılmış 6 alanlı skorları (`llm_direction`, `llm_surprise`, `llm_materiality`, `llm_is_catalyst`, `llm_priced_in`, `llm_confidence`, `llm_impact_signed`).

---

## 3. 2026-12-16 Oturumunda Yapılan Mimari Yükseltmeler
1. **Precision-First Hedef & Intraday Diriltme (`02_align_split.py`, `03_labeling.py`, `config/pipeline.yaml`):**
   - `label_mode: "mfe_up"` (`+1.5%` MFE before `-2.5%` MAE) şampiyon olarak kilitlendi (`directional_up` ablasyonunda 4/4 başlıkta `mfe_up` açık ara üstün çıktı).
   - Intraday için **`post_news_5m`** tepki-barı teyit rejimi (`news_bar_ret`, `news_bar_close_pos`, `news_bar_vol_ratio`, `decision_ts_utc`) ve gün içi mikroyapı (`intraday_vwap_dev`, `dist_from_day_high`, `minutes_since_open`, `close_pos_in_bar`) eklendi.
2. **Qwen2.5-14B-AWQ + 3'lü Ensemble + GPU MLP Text Stacker (`01b_llm_score.py`, `04_train_wf.py`):**
   - `Qwen/Qwen2.5-14B-Instruct-AWQ` 6 alan (`dir`, `surp`, `mat`, `cat`, `priced`, `conf`) çıkarıyor.
   - `_BlendClassifier`: **LightGBM + CatBoost + XGBoost** 3'lü ensemble + `p_up_std` model uzlaşısı.
   - `_GpuMlpBlendTextStacker`: PyTorch CUDA `1024 → 128 → LayerNorm → GELU → Dropout(0.45) → out` + `_GpuL2LogReg` 50/50 harmanı.
3. **Bağımsız KAP Analizörü (`pipeline/kap_analyzer.py` + `tests/test_kap_analyzer.py`):**
   - Bedelsiz (+) vs Bedelli (-) vs Tahsisli ayrımı, tam `%` oranı, SPK aşaması (`1..3`), `kap_terp_factor` & `compute_terp`, Yeni İş *hasılata oran (%)*, Temettü/Temettü Yok, Geri Alım, Yatırım Teşviği/Ceza (`kap_signal_score`, `syn_kap_x_vol`).
4. **Zero-Shot Haber → Sektör → Şirket Yönlendiricisi (`config/bist_sectors.yaml`, `pipeline/sector_router.py`, `tests/test_sector_router.py`):**
   - `ohlcv.parquet`'teki **100/100 BIST hissesi** (+ `BANVT`) **15 sektöre** eşleştirildi.
   - Nadir makro/küresel şokları (*Banvit–Çin, Brent petrol, AB çelik kotası, TCMB/konut kredisi*) zero-shot yakalayıp sıfır look-ahead ile `sector_macro_sentiment_240m`, `sector_macro_shock_240m`, `sector_macro_vol_zscore` olarak ekler.
5. **Colab Runner Güncellemeleri (`notebooks/colab_runner.ipynb`):**
   - `vllm` ve tüm bağımlılıklar Cell 0'a alındı (`huggingface_hub` `EgressLimitError` sürüm çakışması giderildi); Cell 3 & Cell 5'e `importlib.invalidate_caches()` eklendi.

---

## 4. Kanıtlanmış Son OOF Sonuçları (`mfe_up` + Qwen-14B-AWQ + KAP + Sektör Şoku)
- **`intraday_short` (2s):**
  - Qwen-14B Katalizör (146 olay): **`full_hybrid` ROC-AUC `0.681`** (tüm zamanların intraday rekoru).
  - `full_hybrid @0.30`: **43 işlem, %48.84 Precision, PF `1.371`, `+%7.78` net** (`@0.25`: 136 işlem, PF `1.130`, `+%7.93`).
  - `full_hybrid` Top 10%: **%31.43 Hit (`+14.47 pp / 1.85x`)**; `tech_only` Consensus Top 5%: **%33.33 (`+16.37 pp / 1.97x`)**; Bottom 5% Veto: **%5.56 / %6.94** (%93–94 veto).
  - `sector_macro_vol_zscore` Gain önem sırasınde **#1 (%11.8)**.
- **`intraday_mid` (EOD):**
  - `full_hybrid` Top 2%: **%38.71 (`+13.71 pp`)**; Consensus Top 5%: **%41.67 (`+16.67 pp`)**; `tech_only` Consensus Top 5%: **%43.06 (`+18.06 pp`)**; Bottom 5% Veto: **%9.72 / %12.50**.
  - Qwen-14B Katalizör (146 olay): **`nlp_macro` PF `1.609`**, **`full_hybrid` 23 tr %52.17 Prec PF `1.298`**, `tech` PF `1.234`.
  - Bağımsız KAP (`score >= +1.2`): **64 işlem, %41.79 Hit (`+16.79 pp`), PF `1.184`, `+%5.90` net** (`KAP Bedelli Veto <= -0.8`: **%0.00 Hit / %100 Veto**).
- **`overnight_short` (2s):**
  - Qwen-14B Katalizör (249 olay): **`full_hybrid` AUC `0.659`** (`tech_only` `0.653`). Bottom 5% Veto (`tech`): **%8.81 (`-17.25 pp`)**.
- **`overnight_mid` (EOD):**
  - `full_hybrid` Top 2%: **%54.55 (`+13.71 pp`)** (önceki 14B koşuda **%56.06 / `+15.22 pp`**; `@0.55` 37 tr **%56.76 Prec, PF `1.360`, `+%8.47`**).
  - `full_hybrid @0.50`: **85 işlem, %51.76 Precision, PF `1.069`, `+%3.32`**.
  - Bağımsız KAP Bedelli Veto (`<= -0.8`): **%10.00 Hit (`-30.84 pp` — %90 Veto)**.

---

## 5. Sıradaki Adım (Faz 2 — Canlı Bot Servisi)
- [ ] **`serving/playbook.py`:** `p_up`, `p_up_std`, `kap_signal_score`, `sector_macro_shock_240m` ve `llm_is_catalyst` birleştirerek bota sürekli güven skoru + 5 Playbook kodu (`1..5`) üreten karar motoru.
- [ ] **`serving/dedup_store.py`:** Restart-safe 24s SQLite canlı dedup tamponu.
- [ ] **`serving/api.py`:** FastAPI canlı skorlama servisi (`/score/intraday`, `/score/overnight`, `/score/macro`, `/health`).
- [ ] **C# ONNX Export:** `export_onnx=True` doğrulaması.
