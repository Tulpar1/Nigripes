# Nigripes × Kaplan — Araştırma, Deney ve Nihai Üretim Mimarisi (2026-12-27)

> Bu doküman `markeet_analyzeer` (Nigripes Haber/KAP Motoru) ile `Kaplan` (BIST C# Algoritmik Trading Botu) entegrasyonu kapsamında yapılan **16 deneyi**, gerçek C# 5 yıllık / katı OOS portföy doğrulamalarını, **neyin çalışıp neyin çalışmadığını** ve üretime kilitlenen **%85 / %15 İki Kasalı (Two-Sleeve)** nihai mimariyi özetler.

---

## 1. Yönetici Özeti (4 Maddede Nihai Sonuç)

1. **En Yüksek Kaldıraç (`Sleeve A` — Kaplan İç Risk Boyutlandırması `TradeRiskBetSizer.cs`):**
   - Hiçbir dış haber verisine veya kaldıraca ihtiyaç duymadan, yalnızca Kaplan'ın kendi iç değişkenleriyle (`max_cap_pct`, `module`, `entry_weighted_score`, `hour_of_entry`, `regime`, `trend_15m`) `<= -%2` ağır zarar olasılığı **katı OOS `0.758`–`0.766` ROC-AUC** ile tahmin edildi.
   - Modül-içi en riskli `%20` dilimi yarı boyuta (`0.50x`) indiren **`RiskCutOnly` (Expanding)** kuralı, Kaplan'ın gerçek C# `SimulateRealPortfolio` motorunda **her 3 pencerede de** lider oldu:
     - **5 Yıl (`2022–2026`):** `+%1203.83 → +%1291.89` (**`+88.1` puan**), Max DD **`%14.63 → %12.36` (`-2.27p`)**, Calmar **`82.29 → 104.52`**, PF **`2.09 → 2.22`** *(Eşit boyut kontrolü `Flat 0.80`: `+%1063.14`'e karşı **`+228.8` puan** fark!)*.
     - **3.3 Yıl Katı OOS (`2023-08 → 2026-12`, model `<=2023-08` dondurulmuş):** `+%113.81 → +%130.00` (**`+16.2p`**), Max DD **`%14.33 → %12.14` (`-2.19p`)**, Calmar **`7.94 → 10.71`**, PF **`1.60 → 1.73`**.
     - **2026 Katı OOS:** `+%86.77 → +%97.51` (**`+10.7p`**), Max DD **`%8.72 → %8.45`**, PF **`2.44 → 2.68`**.
2. **Neden `Expanding` Pencere `Rolling(N=150)` Pencereden Üstün (`+%1291.89` vs `+%1183.34`):**
   - Uzun süren boğa serilerinde `Rolling(N=150)` ayı rejimindeki yüksek riskli dağılımı unuttuğu için iyi boğa işlemlerinin üst `%20`'sini gereksiz yere `0.50x` kırpıyor. Tam boğa+ayı döngüsünü hatırlayan **`Expanding` (`maxWindowSize=0`) + Çok Rejimli 5Y Canlı Seed** her 3 pencerede de `Rolling(150)`'yi geçti (`5Y +108.6p`, `3.3Y OOS +3.8p`, `2026 +6.7p`).
3. **`Sleeve B` Sadeleştirmesi (0 ML Saf Deterministik Kurumsal Aksiyon):**
   - `NON-TOP30` yan tahtalarda `BERTV2_TOP2` alım sinyali kapatılıp yalnızca **`NEW_BUYBACK` + `MEGA_CONTRACT`**, **asimetrik hisse soğuma (`15G` kâr sonrası / `60G` stop sonrası / `180G` geri alım tekillik)** ve **`09:55` açılış seansı `[-3%, +%5]` limitli emir** uygulandığında:
     - 18M `Sleeve B` saf hisse getirisi `+%7.61 → +%12.02` (`S2`: `+%14.96`), Max DD **`%16.31 → %11.10`**, PF **`1.23 → 1.73` (`S2: 1.91`)**, WR **`%66.7–68.8`** oldu.
     - İşlem sayısı 18 ayda yalnızca `15` keskin nişancı işlem olduğu için kasanın **`%92–94`'ü boş nakitte** kalıyor; boş nakit aracı kurum otomatik **gecelik repo / BPP**'de değerlendiğinde `Sleeve B` düşük korelasyonlu (`Haftalık r = +0.013` 18M, `-0.119` 2026) saf alfa + faiz motoruna dönüşüyor.
4. **Dış Qwen-14B API Bağımlılığı Sıfırlandı:**
   - `%100 Yerel Linear Student` (`student_distill.json`, `0.13 MB`) ve `Multi-Task BERTurk v2 INT8 ONNX` (`111.21 MB`, Google Drive `MyDrive/Nigripes/serving_models/multitask_bist_bert_v2/`) dış API'yi tamamen ikame etti. `BERTurk v2` alım tetikleyicisi yerine **savunma / risk radarı** olarak konumlandırıldı (not: `p_crash >= P95` ile geri alım pozisyonlarını erken kapatmak `BTCIM +10.66%` rallisini erken kestiği için, sert pozisyon kapatma yalnızca deterministik `NEG_SHOCK` ile yapılmalıdır).

---

## 2. Yapılan Tüm Deneyler (1–16) ve Doğrulanmış Sonuçlar

| # | Deney / Modül | Kapsam & Evren | Doğrulanmış Sonuç (Sıfır Look-Ahead) | Karar |
| :---: | --- | --- | --- | :---: |
| 1 | **v1 Qwen-14B OOF → Kaplan** | `TOP29`, 3Y C# | `+%139.68` / DD `%14.05` *(Baz Kaplan: `+%182.29`)* | ❌ Elenen |
| 2 | **%100 Yerel Linear Student v2** (`04d`) | `TOP29`, 3Y C# | `rho=0.706`, `AUC=0.890`. 3Y: `+%171.24` *(Qwen'i `+31.6p` geçti, Baz altında)* | ⚠️ API'yi bitirdi |
| 3 | **Sadece Giriş Vetosu** | `TOP29`, 3Y C# | `+%169.12` (`OVERSOLD` dip dönüşlerini engelledi) | ❌ Elenen |
| 4 | **Purged WF Meta-Labeling** (`07`) | `TOP29`, `705` OOF işlem | `y_heavy_loss (<=-2%)`: **`kaplan_only AUC=0.7657`** vs `news_only=0.4418` | 🏆 Ana Kaldıraç |
| 5 | **101 Hisse Split-Adjusted Event Hunter** (`08`) | `101` hisse (`8,524` OOF) | `10` bedelsiz split düzeltildi. `NON-TOP30` Top %1 PF `1.47`, Çöküş AUC `0.620` | ✅ Veri & Evren |
| 6 | **L1 (Free-Float) + L2 (`10:30` Tape)** (`08b`) | `101` hisse | `10:30` giriş FOMO zirvesi aldı (`PF 0.62`) ❌; L1 Çöküş Alpha `-%2.60` ✅ | ❌ 10:30 elendi |
| 7 | **Katalizör + Geniş Trail** (`08c`) | `4,908` katalizör | Sıkı `-5%` trail (`PF 1.25`) > Geniş `-8%` (`PF 0.85`); metinde bilanço rakamı yok | ⚠️ XBRL gerekli |
| 8 | **Saf Deterministik Kurumsal Aksiyonlar** | `101` hisse, 0 ML | **`NEW_BUYBACK`:** Non-30 Alpha `+%8.36` (Ayıda **PF `3.49`**!) \| **`MEGA_CONTRACT`:** PF `3.10` | 🏆 Sleeve B Çekirdeği |
| 9–10 | **Multi-Task BERTurk v2 (Ticker-Kör + L1)** (`09`) | Colab L4 (~2.6 kredi) | 2026 OOS: `rho=0.723`, `cat AUC=0.874`, `Crash AUC=0.623`, Non-30 Top %2 `PF 2.12` *(2025 H2'de başabaş)* | ✅ Yerel Risk Radarı |
| 11–12 | **Kaplan `TOP29` İçi Boost veya Ortak 4-Slot Haber** | 18A & 2026 OOS | Ortak slotta haber `+6.1k ₺` kazandı ama 19 Kaplan işlemini kilitleyip `-7.9p` fırsat maliyeti yarattı | ❌ Ortak slot elendi |
| 13 | **Gerçek C# `TradeRiskBetSizer` (`RiskCutOnly`)** | `TOP29`, 5Y / 3.3Y OOS / 2026 C# | **5Y:** `+%1291.89` / DD `%12.36` / PF `2.22` \| **3.3Y OOS:** `+%130.00` / DD `%12.14` \| **2026:** `+%97.51` / PF `2.68` | 🏆 **ÜRETİME KİLİTLENDİ** |
| 14 | **`Rolling(N=150)` vs `Expanding` C# Testi** | `TOP29`, 5Y / 3.3Y / 2026 C# | `Rolling(150)`: 5Y `+%1183.34` vs **`Expanding`: `+%1291.89` (`+108.6p`)** | ✅ `Expanding` seçildi |
| 15 | **Sleeve B `10:00` Gap & `XU100` Rejim Denetimi** | `NON-TOP30`, 18M & 2026 | Tavan kilidi (`>=%9.5`): **0 adet**; `%86.5`'i `<+%2` gap. `10:05` piyasa emri `EUREN/OTKAR` kovaladığı için `09:55` limit emir şart | ✅ `09:55` Limit Emir |
| 16 | **Faz 1+3: Saf Deterministik Sleeve B + `%85/%15` Kasa** | 18M & 2026 Günlük MTM | Haftalık korelasyon **`+0.013` (18M) / `-0.119` (2026)**. `%85/%15` (+%35 gecelik repo): 18M MaxDD **`%18.00 → %14.25`**, Calmar **`2.57 → 3.25`**; 2026 MaxDD **`%18.00 → %13.40`**, Calmar **`3.86 → 4.94`** | 🏆 **NİHAİ MİMARİ** |

---

## 3. Gerçek C# `TradeRiskBetSizer` Doğrulama Tablosu (`Kaplan.Console --preset aggressive --use-5m`)

Model (`<= 2023-08-01`, `N=316` işlemde dondurulmuş 50/50 L2 LogReg + 80 ağaç `depth=2` LightGBM) dış bağımlılıksız saf C# (`Kaplan.Core/Core/TradeRiskBetSizer.cs`) olarak gömüldü (`404/404` birim test geçti):

| Dönem | Baseline (`off`) | `Flat 0.80` (Eşit Boyut Kontrol) | `RiskCutOnly` (`Rolling N=150`) | **`RiskCutOnly` (`Expanding` — Üretim)** | `WithinModuleLinear` (`Expanding`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **5 Yıl (`2022–2026`)** | `+%1203.83` / DD `%14.63` / PF `2.09` | `+%1063.14` / DD `%12.64` | `+%1183.34` / DD `%13.31` / PF `2.11` | **`+%1291.89` / DD `%12.36` / Calmar `104.52` / PF `2.22`** | `+%1221.23` / DD `%13.02` / PF `2.31` |
| **3.3Y Katı OOS (`2023-08→2026-12`)** | `+%113.81` / DD `%14.33` / PF `1.60` | `+%102.82` / DD `%11.70` | `+%126.25` / DD `%12.48` / PF `1.68` | **`+%130.00` / DD `%12.14` / Calmar `10.71` / PF `1.73`** | `+%134.96` / DD `%12.81` / PF `1.81` |
| **2026 Katı OOS (`2026-01→2026-12`)** | `+%86.77` / DD `%8.72` / PF `2.44` | — | `+%90.85` / DD `%8.70` / PF `2.55` | **`+%97.51` / DD `%8.45` / Calmar `11.54` / PF `2.68`** | `+%87.91` / DD `%8.05` / PF `2.61` |

---

## 4. Nihai Canlı Portföy Mimarisi (`%85 Sleeve A / %15 Sleeve B`)

| Kasa | Sermaye Payı | Strateji & Emir Kuralı | Boş Nakit Yönetimi | Rolü |
| :--- | :---: | :--- | :--- | :--- |
| **Sleeve A** | **%85** | **Kaplan `TOP29` Swing + `RiskCutOnly` (`Expanding` + 5Y Çok Rejimli Seed) + 0-Slot `NEG_SHOCK` Acil Kalkanı** | Standart seans içi nakit | Ana bileşik getiri motoru (`PF 2.22–2.68`) |
| **Sleeve B** | **%15** | **0 ML Saf `NEW_BUYBACK` + `MEGA_CONTRACT` (`NON-TOP30`)** — `09:40–09:55` açılış seansında `d-1 kapanış × 1.05` limitli emir (`[-3%, +%5]` bandı; seans içi `× 1.03`), `15G` kâr / `60G` stop / `180G` geri alım tekillik cooldown, sadece deterministik `NEG_SHOCK` erken çıkış | **Otomatik Gecelik Repo / BPP** (`%92–94` boş nakit sabah `09:40` öncesi nakde döner) | Sıfır overfit, sıfır korelasyonlu (`r ≈ 0.01`) olay alfası + ayı piyasası desteği (`NEW_BUYBACK` ayıda `PF 3.49`) |
