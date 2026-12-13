# Conversation Handoff — `markeet_analyzeer` (News ML Signal Engine)

> **Son Güncelleme:** 2026-12-13  
> **Kaynak Sohbet:** `1abec3f5` (*Hybrid ML Trading Architecture*, 392 adım)  
> **Aktif Dal:** `feat/phase1-mvp` (son commit `8aea99b`, `33/33` pytest geçiyor)  
> **Google Drive / Colab:** `MyDrive/Nigripes` — `notebooks/colab_runner.ipynb`

---

## 1. Proje Amacı ve Nihai Hedef
BIST (TR) ve global haber akışını 5 dakikalık düzeltilmiş OHLCV + `XU100` verisiyle **sıfır veri sızıntılı** (look-ahead bias olmadan) hizalayarak, canlı işlem botuna doğrudan emir açmak yerine **4–5 farklı deterministik Playbook sinyali** (`1..5`) üretecek hibrit bir ML sinyal motoru kurmak.

- **Faz 1 (Mevcut — MVP):** Yalnızca `TICKER` + `TR_MACRO` (~94,862 haber) ve 23 BIST30 hissesi (~2.5M 5dk mum) üzerinde tek motor **LightGBM** ile **3'lü Ablation Kapısını** (`tech_only` vs `nlp_macro_only` vs `full_hybrid`) geçmek ve gerçek finansal sinyali kanıtlamak.
- **Faz 2 (Ertelendi — Go/No-Go Kapısı Geçilince):** `GLOBAL_MACRO` (~465k haber), `serving/api.py`, 24s SQLite canlı dedup tamponu, 5 Playbook kodu ve **C# ONNX Runtime** (`zipmap=False`, `ScalarPlattCalibrator`, `One-Hot float32`) entegrasyonu.

---

## 2. Kurulan Mimari ve Modüller (`pipeline/`)
Tüm parametreler `config/pipeline.yaml` ve Pydantic v2 `pipeline/config_loader.py` üzerinden yönetilir:

1. **`pipeline/00_normalize.py`**:
   - `master_news_2022_plus.parquet` (`published_at_utc+3` → `published_at_utc` UTC), eksik `disclosureClass` alanının KAP başlık regex'inden türetilmesi (`FINANSAL_RAPOR`, `YENI_IS`, `TEMETTU`, `SERMAYE`, `ODA_GENEL`, `DIGER_KAP`, `NON_KAP`), `include_global_macro: false` filtresi.
   - `ohlcv.parquet` (`bar_time` → `timestamp` UTC, `float32`, `XU100` benchmark).
2. **`pipeline/01_embed.py`**:
   - Colab T4 FP16 `BAAI/bge-m3` (`max_body_chars: 1000`, 25k satırlık atomik Drive Parquet checkpoint/resume, `pa.ListArray.from_arrays` zero-copy yazım) + TR/EN **Zero-Shot Finansal Prototip Skoru** (`zs_fin_pos`, `zs_fin_neg`, `zs_fin_diff`).
3. **`pipeline/01_dedup_link.py`**:
   - **Önce** rol ayrımı (`1 <= len(tickers) <= 3` → `events_ticker`; `TR_MACRO` ve `len(tickers) >= 4` → `macro_stream`).
   - **Sonra** `events_ticker` için **hisse bazlı** 24s Cosine > 0.85 dedup + `source == "kap"` koruma bayrağı; `macro_stream` için global 24s dedup.
4. **`pipeline/02_align_split.py`**:
   - Kapsam bazlı 5dk makro ızgara (`tr_macro_vol_zscore`, `*_zs_fin_diff_zscore`), `closed="left"` + `eps=1e-6` + gün içi seans bloğu (mevsimselliksiz 30g Z-skoru), Overnight hafta içi/hafta sonu kıyaslaması için `overnight_news_per_hour` + 0-haberli gece reindexing + ilk 30 gün warm-up dışlama.
   - `overnight_regime: "post_open_1005"` kilidi (ilk 5dk `10:00–10:05` barı + `opening_gap_ratio` özellik; giriş `10:05 Open`).
5. **`pipeline/03_labeling.py`**:
   - Slippagesız saf giriş (`next_bar_open` / `10:05 Open`), yüzdesel `atr_pct = ATR / Close` + `min_barrier_pct` tabanlı Alpha ($R_{\text{hisse}} - R_{\text{endeks}}$) Triple Barrier, `17:55` EOD Cap ve `label_end_ts`.
6. **`pipeline/04_train_wf.py`**:
   - `Train (18a) → Purge(label_end_ts) + 24s Embargo → Calib (4a) → Purge + 24s Embargo → Test (6a)`.
   - Train-only inner-CV L2 `LogisticRegression` OOF text stacker (`[text_p_down, text_p_up]`), `One-Hot float32` kategorikler, **C#-uyumlu `ScalarPlattCalibrator`** (`platt_a`/`platt_b`) + `zipmap=False` ONNX/JSON bundle export.
7. **`pipeline/05_backtest.py`**:
   - Faz 1 Long-Only (`allow_short: false`), BIST tavan/taban kilidi (`limit_lock_pct: 0.095` → `missed_fill`), giriş mumunu dahil eden kötümser SL/TP, `%0.25` tek yön maliyet ve **3'lü Ablation + Go/No-Go Kapısı (`PF > 1.25`)**.

---

## 3. Son Teşhisler ve Yapılan Son İyileştirmeler (`8aea99b`)
İlk Colab koşusunda `nlp_macro_only` AUC `0.51–0.53` çıkınca yapılan veri teşhisi 3 kök nedeni ortaya koydu:
1. Eşleşen 5,692 haberin %83'ü KAP, ancak %56'sı rutin prosedür (`ODA_GENEL`, `DIGER_KAP`); asıl katalizörler (`FINANSAL_RAPOR`, `YENI_IS`, `TEMETTU`, `SERMAYE`) gürültü içinde boğuluyordu.
2. Fold başına `intraday`'de ~350, `overnight`'ta ~1,000 satır varken 53 sütun (12 PCA dahil) + gevşek LightGBM aşırı öğrenme (overfitting) yapıyordu.
3. `ohlcv.parquet` yalnızca 23 BIST30 hissesini içerdiği için hisse haberlerinin %90.7'si eğitime giremiyor (`EKGYO`, `MPARK`, `AHGAZ`, `GESAN`, `ENERY`, `MIATK`, `KONTR` eksik).

**Buna karşı uygulanan ve Drive'da güncellenen iyileştirmeler:**
- Denetimsiz PCA kapatıldı (`pca_components: 0`) → ~18 kompakt yönlü özellik.
- Sıkı regularize sığ LightGBM (`max_depth=3`, `num_leaves=7`, `min_child_samples=30`, `reg_alpha=1.0`, `reg_lambda=5.0`, `colsample_bytree=0.6`, `learning_rate=0.03`).
- 3 sınıflı hedef yerine **Binary UP (`y_up`)** hedefi + `mid` vadesinde gün sonu (`EOD`) + `min_barrier_pct: 0.015` (%1.5).
- Rapora **Yüksek Etkili KAP Katalizör Kırılımı** (`YENI_IS`, `FINANSAL_RAPOR`, `TEMETTU`, `SERMAYE`) eklendi.

---

## 4. Kaldığımız Yer & Sonraki Adımlar
- [ ] **Google Colab'da son koşunun (`MyDrive/Nigripes/reports/*/ablation_report.md`) sonuçlarını incele** (kullanıcı Colab'ı yeniden başlattı ve ~20 dk sonra sonuç kontrolü istedi).
- [ ] Eğer `Full Hybrid > Tech-Only` ve katalizör kırılımında anlamlı AUC/PF artışı yakalandıysa **Faz 2**'ye geç: 4–5 Playbook sinyal katmanı, `GLOBAL_MACRO` testi ve C# ONNX Runtime entegrasyonu.
- [ ] (Opsiyonel) Başka BIST100 hisselerinin 5dk OHLCV verisi temin edilebilirse `ohlcv.parquet` genişletilerek eğitim verisi 5–8x artırılabilir.

